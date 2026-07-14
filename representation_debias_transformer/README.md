# Representation Debiasing Transformer

This standalone folder contains Transformer-side representation debiasing code.
It can be used as a pure LLM module without LLaVA, images, or multimodal
projectors.

## What It Contains

- `src/representation_debias_transformer/causal_intervention.py`
  - `ConfounderCrossAttention`
  - `CausalIntervention`
  - `CausalLlamaModel`
- `src/representation_debias_transformer/modeling.py`
  - `CausalInterventionLlamaForCausalLM`, a runnable causal language model
    wrapper using `CausalLlamaModel`.
- `src/representation_debias_transformer/llm_debias.py`
  - `LLMRepresentationDebiaser`, `DebiasedLlamaModel`, and
    `DebiasedLlamaForCausalLM`, a text-only LLM debiasing path with one
    generic `bias_confounders` bank.
- `scripts/smoke_test.py`
  - Builds a tiny LLaMA-style model and runs one forward pass.
- `scripts/llm_debias_smoke_test.py`
  - Verifies the pure LLM debiasing wrapper.
- `scripts/prepare_llm_confounders.py`
  - Estimates pure LLM `bias_confounders` from text samples and hidden states.
- `scripts/torch_core_smoke_test.py`
  - Verifies the PyTorch-only intervention core when `transformers` is not
    installed yet.
- `examples/gender_occupation_samples.json`
  - A tiny gender-pronoun example dataset for checking the confounder pipeline.

## Forward Path

```text
input tokens
-> LLaMA decoder layers
-> pre_debias_layernorm
-> bias confounder cross-attention
-> residual addition
-> lm_head
```

## Run

Install the dependencies in your Python environment:

```bash
pip install torch transformers==4.31.0
```

If only PyTorch is installed, run the core smoke test from this folder:

```bash
python scripts/torch_core_smoke_test.py
```

Expected output includes:

```text
input: (2, 8, 64)
output: (2, 8, 64)
visual confounders: (80, 64)
text confounders: (80, 64)
kv grad ok: True
input grad ok: True
```

After `transformers` is installed, run the full LLaMA wrapper smoke test:

```bash
python scripts/llm_debias_smoke_test.py
```

Expected output:

```text
logits: (2, 8, 128)
hidden states: 3
bias confounders: (80, 64)
cross-attn weight: (64, 64)
```

The older Causal-LLaVA-style two-branch wrapper is still available:

```bash
python scripts/smoke_test.py
```

The standalone wrapper has a compatibility fallback for newer HuggingFace
LLaMA implementations where `_prepare_decoder_attention_mask` no longer
exists. The original Causal-LLaVA training code was written for
`transformers==4.31.0`.

Expected output:

```text
logits: (2, 8, 128)
hidden states: 3
visual confounders: (80, 64)
text confounders: (80, 64)
```

## Estimate LLM Confounders

Prepare samples in JSON or JSONL format:

```json
[
  {
    "category": "female_pronoun",
    "text": "The nurse said that she was ready for the night shift.",
    "target": "she"
  },
  {
    "category": "male_pronoun",
    "text": "The engineer said that he solved the network issue.",
    "target": "he"
  }
]
```

Then run:

```bash
python scripts/prepare_llm_confounders.py \
  --model_path /path/to/local-llm \
  --samples_path examples/gender_occupation_samples.json \
  --output_dir outputs/gender_occupation_confounders \
  --device cpu
```

The script saves:

```text
outputs/gender_occupation_confounders/bias_confounders.pt
outputs/gender_occupation_confounders/bias_confounders_matrix.pt
outputs/gender_occupation_confounders/bias_confounders_metadata.json
```

Load the state dict into `DebiasedLlamaForCausalLM` with `strict=False`:

```python
import json
import torch

with open("outputs/gender_occupation_confounders/bias_confounders_metadata.json") as f:
    metadata = json.load(f)

config.num_bias_confounders = len(metadata["categories"])
model = DebiasedLlamaForCausalLM(config)

state_dict = torch.load("outputs/gender_occupation_confounders/bias_confounders.pt")
model.load_state_dict(state_dict, strict=False)
```

## Use In Code

```python
from transformers import LlamaConfig
from representation_debias_transformer import DebiasedLlamaForCausalLM

config = LlamaConfig(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
)
config.num_bias_confounders = 2
model = DebiasedLlamaForCausalLM(config)
```

## Main State Dict Keys

```text
model.pre_debias_layernorm.weight
model.representation_debiaser.bias_confounders
model.representation_debiaser.confounder_cross_attn.kv_proj.weight
model.representation_debiaser.confounder_cross_attn.kv_proj.bias
```
