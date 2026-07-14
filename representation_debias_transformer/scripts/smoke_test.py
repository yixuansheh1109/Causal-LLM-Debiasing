from pathlib import Path
import sys

import torch
from transformers import LlamaConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from representation_debias_transformer import CausalInterventionLlamaForCausalLM


def main():
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    model = CausalInterventionLlamaForCausalLM(config)
    model.eval()

    input_ids = torch.randint(1, config.vocab_size, (2, 8))
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

    print("logits:", tuple(outputs.logits.shape))
    print("hidden states:", len(outputs.hidden_states))
    print("visual confounders:", tuple(model.model.causal_intervention.visual_confounders.shape))
    print("text confounders:", tuple(model.model.causal_intervention.text_confounders.shape))


if __name__ == "__main__":
    main()
