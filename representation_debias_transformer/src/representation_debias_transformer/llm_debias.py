from typing import Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import CrossEntropyLoss

from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaForCausalLM, LlamaModel, LlamaPreTrainedModel, LlamaRMSNorm

from .causal_intervention import ConfounderCrossAttention


class LLMRepresentationDebiaser(nn.Module):
    """Text-only representation debiasing module for causal language models."""

    def __init__(self, hidden_size: int, num_heads: int, num_confounders: int = 80):
        super().__init__()
        self.confounder_cross_attn = ConfounderCrossAttention(hidden_size, num_heads)
        self.bias_confounders = nn.Parameter(
            torch.zeros(num_confounders, hidden_size), requires_grad=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size = hidden_states.size(0)
        confounders = self.bias_confounders.unsqueeze(0).expand(batch_size, -1, -1)
        return self.confounder_cross_attn(
            query=hidden_states,
            key=confounders,
            value=confounders,
        )


class DebiasedLlamaModel(LlamaModel):
    """LLaMA backbone with a text-only representation debiaser."""

    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.pre_debias_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        num_confounders = getattr(config, "num_bias_confounders", 80)
        self.representation_debiaser = LLMRepresentationDebiaser(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_confounders=num_confounders,
        )

    def _apply_debiaser(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.pre_debias_layernorm(hidden_states)
        return self.representation_debiaser(hidden_states) + residual

    def forward(self, *args, **kwargs) -> Union[Tuple, BaseModelOutputWithPast]:
        return_dict = kwargs.get("return_dict")
        if return_dict is None:
            return_dict = self.config.use_return_dict

        output_hidden_states = kwargs.get("output_hidden_states")
        outputs = super().forward(*args, **kwargs)
        hidden_states = self._apply_debiaser(outputs[0])

        if not return_dict:
            return (hidden_states,) + outputs[1:]

        all_hidden_states = outputs.hidden_states
        if output_hidden_states and all_hidden_states is not None:
            all_hidden_states = all_hidden_states[:-1] + (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=outputs.past_key_values,
            hidden_states=all_hidden_states,
            attentions=outputs.attentions,
        )


class DebiasedLlamaForCausalLM(LlamaForCausalLM):
    """Runnable text-only LLaMA causal LM with representation debiasing."""

    config_class = LlamaConfig

    def __init__(self, config: LlamaConfig):
        LlamaPreTrainedModel.__init__(self, config)
        self.model = DebiasedLlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[object] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
