"""Evaluate Granite with INT8 query and attention output projections."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.granitemoe.modeling_granitemoe import (
    ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb, eager_attention_forward,
)

from torch_gpu_optimization.granite.benchmarks.granite_dense_int8_bench import CALIBRATION, HELD_OUT, WINDOW
from torch_gpu_optimization.granite.benchmarks.granite_model_bench import evaluate, measure
from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance
from torch_gpu_optimization.granite.granite_rope import rotary_single
from torch_gpu_optimization.linear.linear_int8 import linear_int8, linear_int8_single, quantize_rows_int8
from torch_gpu_optimization.linear.benchmarks.linear_int8_dynamic_bench import torch_quantize


class Int8Projection(torch.nn.Module):
    def __init__(self, weight, peak=None, weight_peak=None):
        super().__init__()
        if peak is not None:
            w32 = weight.float()
            if weight_peak is None:
                weight_peak = w32.abs().amax(0)
            factor = peak.clamp_min(1e-5).sqrt() / weight_peak.clamp_min(1e-5).sqrt()
            inverse = factor.reciprocal()
            weight = w32 * factor
        else:
            inverse = None
        q, scale = torch_quantize(weight)
        self.fuse_single = False
        self.register_buffer("weight", q)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("inverse", inverse)
        self.register_buffer("bias", torch.zeros(q.shape[0], device=q.device))

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        if self.fuse_single and flat.shape[0] == 1 and flat.shape[1] <= 4096 and flat.dtype == torch.bfloat16:
            out = linear_int8_single(flat, self.weight, self.weight_scale, self.bias,
                                     inverse_channel_scale=self.inverse, tile=4)
        else:
            q, s = quantize_rows_int8(flat, inverse_channel_scale=self.inverse)
            tile = (16, 64, 64) if flat.shape[0] <= 16 else (64, 64, 64)
            out = linear_int8(q, self.weight, s, self.weight_scale, self.bias, tile=tile)
        return out.reshape(*x.shape[:-1], self.weight.shape[0])


class PackedInt8Attention(torch.nn.Module):
    """Granite attention with one shared INT8 QKV projection."""

    def __init__(self, original, packed, sizes):
        super().__init__()
        self.fuse_rope = False
        self.qkv = packed
        self.qkv_sizes = sizes
        self.o_proj = original.o_proj
        self.config = original.config
        self.layer_idx = original.layer_idx
        self.head_dim = original.head_dim
        self.num_key_value_groups = original.num_key_value_groups
        self.scaling = original.scaling
        self.attention_dropout = original.attention_dropout
        self.is_causal = original.is_causal

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, **kwargs):
        # Attention operations follow Apache-2.0 Transformers GraniteMoeAttention (v5.20.0).
        input_shape = hidden_states.shape[:-1]
        head_shape = (*input_shape, -1, self.head_dim)
        q, k, v = (part.view(head_shape).transpose(1, 2)
                   for part in self.qkv(hidden_states).split(self.qkv_sizes, dim=-1))
        cos, sin = position_embeddings
        if (self.fuse_rope and input_shape == (1, 1) and q.is_cuda
                and q.dtype == cos.dtype == sin.dtype == torch.bfloat16
                and q.device == cos.device == sin.device
                and cos.shape == sin.shape == (1, 1, self.head_dim) and self.head_dim % 2 == 0):
            q, k = rotary_single(q, k, cos, sin)
        else:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        output, weights = attention(self, q, k, v, attention_mask,
                                    dropout=self.attention_dropout if self.training else 0.0,
                                    scaling=self.scaling, **kwargs)
        return self.o_proj(output.reshape(*input_shape, -1).contiguous()), weights


def install_int8(model, targets, maxima, qkv):
    for key, owner, name in targets:
        module = getattr(owner, name)
        if module.bias is not None:
            raise ValueError("Expected bias-free Granite attention projections")
        if qkv == "fused" and name == "q_proj":
            layer = model.model.layers[owner.layer_idx]
            names = ("q_proj", "k_proj", "v_proj")
            projections = [getattr(owner, part) for part in names]
            if any(proj.bias is not None for proj in projections):
                raise ValueError("Expected bias-free Granite QKV projections")
            weights = [proj.weight for proj in projections]
            shared_peak = maxima.get(key)
            if shared_peak is None:
                packed = Int8Projection(torch.cat(weights))
            else:
                peak_w = torch.stack([w.float().abs().amax(0) for w in weights]).amax(0)
                # Independent SmoothQuant factors vary with the weight matrix.
                # Both QKV variants are calibrated with the combined weight maximum.
                packed = Int8Projection(torch.cat(weights), shared_peak, peak_w)
            layer.self_attn = PackedInt8Attention(owner, packed, tuple(w.shape[0] for w in weights)).eval()
        elif qkv == "fused":
            # The packed attention owns the replacement output projection.
            layer = model.model.layers[owner.layer_idx]
            projection = Int8Projection(module.weight, maxima.get(key))
            layer.self_attn.o_proj = projection
        elif qkv == "separate" and name == "q_proj":
            modules = [getattr(owner, part) for part in ("q_proj", "k_proj", "v_proj")]
            if any(proj.bias is not None for proj in modules):
                raise ValueError("Expected bias-free Granite QKV projections")
            peak = maxima.get(key)
            peak_w = (torch.stack([proj.weight.float().abs().amax(0) for proj in modules]).amax(0)
                      if peak is not None else None)
            for part, proj in zip(("q_proj", "k_proj", "v_proj"), modules):
                setattr(owner, part, Int8Projection(proj.weight, peak, peak_w))
        else:
            setattr(owner, name, Int8Projection(module.weight, maxima.get(key)))


def projections(model):
    return [(f"{index}.{name}", layer.self_attn, name)
            for index, layer in enumerate(model.model.layers)
            for name in ("q_proj", "o_proj")]


def calibrate(model, ids, targets):
    maxima, hooks = {}, []

    def collect(key):
        def hook(_module, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            peak = x.abs().amax(0)
            maxima[key] = torch.maximum(maxima[key], peak) if key in maxima else peak
        return hook

    try:
        for key, owner, name in targets:
            hooks.append(getattr(owner, name).register_forward_pre_hook(collect(key)))
        for offset in CALIBRATION:
            model(input_ids=ids[offset:offset + WINDOW].unsqueeze(0), use_cache=False, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    if len(maxima) != len(targets):
        raise RuntimeError("Some projections were not observed during calibration")
    return maxima


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=("bf16", "rowwise", "smooth"))
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--qkv", choices=("original", "separate", "fused"), default="original")
    args = parser.parse_args()
    if args.mode == "bf16" and args.qkv != "original":
        parser.error("--qkv applies to INT8 modes only")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    tokens = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    if len(tokens) < max(HELD_OUT) + 4 * WINDOW + 1:
        raise ValueError("Corpus is shorter than the requested test windows")
    ids = torch.tensor(tokens, device="cuda")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").eval().cuda()
    targets = projections(model)
    maxima = calibrate(model, ids, targets) if args.mode == "smooth" else {}
    if args.mode != "bf16":
        install_int8(model, targets, maxima, args.qkv)
    projection_count = len(targets)
    del maxima, targets
    torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    environment = benchmark_provenance(args.model, args.corpus)
    environment.update(mode=args.mode, torch=str(torch.__version__),
                       token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                       calibration_offsets=CALIBRATION, held_out_offsets=HELD_OUT,
                       num_projections=projection_count * (1 if args.qkv == "original" else 2),
                       qkv=args.qkv, dtype="bfloat16", attention="sdpa",
                       timing_only=args.timing_only)
    (args.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")

    def forward(x):
        return model(input_ids=x, use_cache=False, logits_to_keep=1).logits

    if args.profile:
        x = ids[HELD_OUT[0]:HELD_OUT[0] + WINDOW].unsqueeze(0)
        forward(x)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(5):
                forward(x)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return
    results = dict(quality={}, latency={}, generated={})
    for offset in HELD_OUT:
        corpus = ids[offset:offset + 4 * WINDOW + 1]
        if not args.timing_only:
            results["quality"][offset] = evaluate(model, corpus, 4, WINDOW)
        results["latency"][offset] = {}
        for length in (16, 128, WINDOW):
            x = corpus[:length].unsqueeze(0)
            output, stats = measure(lambda: forward(x), 9)
            del output
            results["latency"][offset][length] = stats
        if not args.timing_only:
            generation = model.generate(corpus[:128].unsqueeze(0), do_sample=False,
                                        max_new_tokens=32, min_new_tokens=32, use_cache=True)
            results["generated"][offset] = generation[0, 128:].tolist()
            print(args.mode, offset, results["quality"][offset]["perplexity"], flush=True)
        else:
            print(args.mode, offset, "timed", flush=True)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
