"""Explicit single-token Granite decoder with cross-layer residual scheduling."""

import torch
from transformers.masking_utils import create_causal_mask

from torch_gpu_optimization.granite.granite_lm_head import scaled_lm_head


def interlayer_logits(model, input_ids, cache, *, fuse, expert_sum=False, fused_router=False, router_projection=False, fused_head=False):
    """Run one eager cached Granite step in the matched experimental loop."""
    if input_ids.shape != (1, 1) or torch.is_grad_enabled():
        raise ValueError("The experimental loop supports batch-one inference only")
    decoder = model.model
    # Preserve decoder positions, mask and output scaling from Transformers 5.20.0.
    embeddings = decoder.embed_tokens(input_ids)
    positions = (torch.arange(1, device=embeddings.device) + cache.get_seq_length()).unsqueeze(0)
    mask = create_causal_mask(config=decoder.config, inputs_embeds=embeddings,
                              attention_mask=None, past_key_values=cache, position_ids=positions)
    hidden = embeddings * decoder.embedding_multiplier
    rotary = decoder.rotary_emb(hidden, positions)
    layers = decoder.layers[:decoder.config.num_hidden_layers]
    normalized = layers[0].input_layernorm(hidden)
    next_norms = [layer.input_layernorm for layer in layers[1:]] + [decoder.norm]
    for layer, next_norm in zip(layers, next_norms):
        residual, moe = layer.residual_components(
            hidden, normalized, expert_rows=expert_sum, fused_router=fused_router,
            router_projection=router_projection,
            attention_mask=mask, past_key_values=cache,
            position_embeddings=rotary, position_ids=positions, use_cache=True,
        )
        if expert_sum:
            hidden, normalized = next_norm.add_scaled_experts(residual, moe, layer.residual_multiplier)
        elif fuse:
            hidden, normalized = next_norm.add_scaled(residual, moe, layer.residual_multiplier)
        else:
            hidden = residual + moe * layer.residual_multiplier
            normalized = next_norm(hidden)
    if fused_head:
        return scaled_lm_head(normalized, model.lm_head, model.config.logits_scaling)
    return model.lm_head(normalized) / model.config.logits_scaling
