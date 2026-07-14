from pathlib import Path
import sys
import types

import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))


def install_transformers_stubs():
    """Allow importing the core module when transformers is not installed."""
    transformers = types.ModuleType("transformers")
    modeling_outputs = types.ModuleType("transformers.modeling_outputs")
    models = types.ModuleType("transformers.models")
    llama = types.ModuleType("transformers.models.llama")
    configuration_llama = types.ModuleType("transformers.models.llama.configuration_llama")
    modeling_llama = types.ModuleType("transformers.models.llama.modeling_llama")

    class BaseModelOutputWithPast:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def __getitem__(self, index):
            values = (
                self.__dict__.get("last_hidden_state"),
                self.__dict__.get("past_key_values"),
                self.__dict__.get("hidden_states"),
                self.__dict__.get("attentions"),
            )
            return values[index]

    class CausalLMOutputWithPast:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class LlamaConfig:
        pass

    class LlamaPreTrainedModel(nn.Module):
        def __init__(self, config=None):
            super().__init__()
            self.config = config

        def post_init(self):
            pass

    class LlamaModel(nn.Module):
        pass

    class LlamaForCausalLM(LlamaPreTrainedModel):
        pass

    class LlamaRMSNorm(nn.Module):
        def __init__(self, hidden_size, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.variance_epsilon = eps

        def forward(self, hidden_states):
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
            return self.weight * hidden_states

    class Logger:
        def warning_once(self, message):
            print(message)

    modeling_outputs.BaseModelOutputWithPast = BaseModelOutputWithPast
    modeling_outputs.CausalLMOutputWithPast = CausalLMOutputWithPast
    configuration_llama.LlamaConfig = LlamaConfig
    modeling_llama.LlamaForCausalLM = LlamaForCausalLM
    modeling_llama.LlamaModel = LlamaModel
    modeling_llama.LlamaPreTrainedModel = LlamaPreTrainedModel
    modeling_llama.LlamaRMSNorm = LlamaRMSNorm
    modeling_llama.logger = Logger()

    sys.modules["transformers"] = transformers
    sys.modules["transformers.modeling_outputs"] = modeling_outputs
    sys.modules["transformers.models"] = models
    sys.modules["transformers.models.llama"] = llama
    sys.modules["transformers.models.llama.configuration_llama"] = configuration_llama
    sys.modules["transformers.models.llama.modeling_llama"] = modeling_llama


def main():
    try:
        from representation_debias_transformer import CausalIntervention
    except ModuleNotFoundError as exc:
        if exc.name != "transformers":
            raise
        install_transformers_stubs()
        from representation_debias_transformer import CausalIntervention

    torch.manual_seed(0)
    hidden_states = torch.randn(2, 8, 64, requires_grad=True)
    module = CausalIntervention(hidden_size=64, num_heads=4, num_confounders=80)

    output = module(hidden_states)
    loss = output.square().mean()
    loss.backward()

    print("input:", tuple(hidden_states.shape))
    print("output:", tuple(output.shape))
    print("visual confounders:", tuple(module.visual_confounders.shape))
    print("text confounders:", tuple(module.text_confounders.shape))
    print("kv grad ok:", module.visual_cross_attn.kv_proj.weight.grad is not None)
    print("input grad ok:", hidden_states.grad is not None)


if __name__ == "__main__":
    main()
