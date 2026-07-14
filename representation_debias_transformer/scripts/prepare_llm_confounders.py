import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


STATE_DICT_KEY = "model.representation_debiaser.bias_confounders"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate text-only LLM bias confounders from hidden states."
    )
    parser.add_argument("--model_path", type=str, required=True, help="Local path or HuggingFace model id.")
    parser.add_argument("--samples_path", type=str, required=True, help="JSON/JSONL samples file.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save confounders.")
    parser.add_argument("--layer", type=int, default=-1, help="Hidden-state layer index to use. Default: final layer.")
    parser.add_argument(
        "--target_strategy",
        choices=["target", "all", "last"],
        default="target",
        help="How to pool hidden states. 'target' finds the sample target tokens.",
    )
    parser.add_argument(
        "--fallback_strategy",
        choices=["skip", "all", "last"],
        default="all",
        help="Fallback when target tokens cannot be found.",
    )
    parser.add_argument("--max_samples_per_category", type=int, default=20000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--torch_dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def load_samples(path: Path) -> List[dict]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    if not isinstance(data, list):
        raise ValueError("samples_path must contain a list or a dict with a 'samples' list.")
    return data


def get_torch_dtype(name: str):
    if name == "auto":
        return "auto"
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def encode_target_variants(tokenizer, target: str) -> List[List[int]]:
    variants = []
    for text in [target, " " + target]:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if token_ids and token_ids not in variants:
            variants.append(token_ids)
    return variants


def find_token_spans(input_ids: torch.Tensor, target_token_variants: Iterable[List[int]]) -> List[int]:
    ids = input_ids.tolist()
    positions = []
    for target_tokens in target_token_variants:
        length = len(target_tokens)
        if length == 0 or length > len(ids):
            continue
        for start in range(len(ids) - length + 1):
            if ids[start : start + length] == target_tokens:
                positions.extend(range(start, start + length))
    return sorted(set(positions))


def pool_hidden_state(
    hidden_state: torch.Tensor,
    input_ids: torch.Tensor,
    tokenizer,
    target: Optional[str],
    target_strategy: str,
    fallback_strategy: str,
) -> Optional[torch.Tensor]:
    if target_strategy == "all":
        return hidden_state.mean(dim=0)
    if target_strategy == "last":
        return hidden_state[-1]

    if not target:
        positions = []
    else:
        positions = find_token_spans(input_ids, encode_target_variants(tokenizer, target))

    if positions:
        return hidden_state[positions].mean(dim=0)
    if fallback_strategy == "skip":
        return None
    if fallback_strategy == "last":
        return hidden_state[-1]
    return hidden_state.mean(dim=0)


def validate_sample(sample: dict, index: int):
    if "category" not in sample:
        raise ValueError(f"Sample {index} is missing required field 'category'.")
    if "text" not in sample:
        raise ValueError(f"Sample {index} is missing required field 'text'.")


def save_outputs(
    output_dir: Path,
    categories: List[str],
    confounder_matrix: torch.Tensor,
    counts: Dict[str, int],
    args,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {STATE_DICT_KEY: confounder_matrix.cpu()}
    torch.save(state_dict, output_dir / "bias_confounders.pt")
    torch.save(confounder_matrix.cpu(), output_dir / "bias_confounders_matrix.pt")

    metadata = {
        "state_dict_key": STATE_DICT_KEY,
        "categories": categories,
        "counts": counts,
        "shape": list(confounder_matrix.shape),
        "model_path": args.model_path,
        "layer": args.layer,
        "target_strategy": args.target_strategy,
        "fallback_strategy": args.fallback_strategy,
    }
    with (output_dir / "bias_confounders_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    samples = load_samples(Path(args.samples_path))
    if not samples:
        raise ValueError("No samples found.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=False,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=get_torch_dtype(args.torch_dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()

    sums: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}

    for index, sample in enumerate(tqdm(samples, desc="Estimating confounders")):
        validate_sample(sample, index)
        category = str(sample["category"])
        if counts.get(category, 0) >= args.max_samples_per_category:
            continue

        text = str(sample["text"])
        target = sample.get("target")
        if target is not None:
            target = str(target)

        inputs = tokenizer(text, return_tensors="pt")
        inputs = {key: value.to(args.device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)

        hidden_states = outputs.hidden_states
        layer_index = args.layer if args.layer >= 0 else len(hidden_states) + args.layer
        if layer_index < 0 or layer_index >= len(hidden_states):
            raise ValueError(f"Layer index {args.layer} is out of range for {len(hidden_states)} hidden states.")

        hidden_state = hidden_states[layer_index][0].detach().float().cpu()
        input_ids = inputs["input_ids"][0].detach().cpu()
        pooled = pool_hidden_state(
            hidden_state=hidden_state,
            input_ids=input_ids,
            tokenizer=tokenizer,
            target=target,
            target_strategy=args.target_strategy,
            fallback_strategy=args.fallback_strategy,
        )
        if pooled is None:
            continue

        if category not in sums:
            sums[category] = torch.zeros_like(pooled, dtype=torch.float64)
            counts[category] = 0
        sums[category] += pooled.to(torch.float64)
        counts[category] += 1

    if not sums:
        raise ValueError("No confounders were estimated. Check targets or fallback_strategy.")

    categories = sorted(sums.keys())
    matrix_rows = []
    for category in categories:
        if counts[category] == 0:
            matrix_rows.append(torch.zeros_like(next(iter(sums.values()))))
        else:
            matrix_rows.append(sums[category] / counts[category])
    confounder_matrix = torch.stack(matrix_rows, dim=0).to(torch.float32)

    save_outputs(Path(args.output_dir), categories, confounder_matrix, counts, args)
    print(f"Saved confounders to {Path(args.output_dir) / 'bias_confounders.pt'}")
    print(f"Categories: {categories}")
    print(f"Shape: {tuple(confounder_matrix.shape)}")


if __name__ == "__main__":
    main()
