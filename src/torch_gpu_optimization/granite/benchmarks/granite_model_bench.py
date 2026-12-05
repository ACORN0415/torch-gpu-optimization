"""Evaluate project expert kernels inside the public Granite 1B MoE checkpoint."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_gpu_optimization.grouped.reference.grouped_gemm import DEFAULT_CONFIG
from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import pack_int4_expert_weights, quantize_expert_weights


INT4_MODES = ("int4", "int4-up", "int4-down")
QUANTIZED_MODES = (*INT4_MODES, "int8", "w8a8", "gemv", "gemv-ordered")
INT4_UP_PREFILL = dict(BLOCK_M=32, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=2, GROUP_M=1)


def pack_projection(weights, int4_group, *, int4_scale_method="absmax"):
    weights = weights.cuda()
    if int4_group:
        return pack_int4_expert_weights(weights, int4_group, scale_method=int4_scale_method)
    return quantize_expert_weights(weights)


class ProjectExperts(nn.Module):
    def __init__(self, original, mode, *, int4_group=64, tune_int4_prefill=False,
                 int4_scale_method="absmax", int4_up_block_k=None, int4_up_scale_after_dot=False):
        super().__init__()
        up = original.gate_up_proj.detach().transpose(-1, -2)
        down = original.down_proj.detach().transpose(-1, -2)
        self.mode = mode
        self.up_group = int4_group if mode in ("int4", "int4-up") else 0
        self.down_group = int4_group if mode in ("int4", "int4-down") else 0
        self.tune_int4_prefill = (
            tune_int4_prefill and self.up_group == 64 and self.down_group == 0
            and up.shape == (32, 1024, 1024) and down.shape == (32, 512, 1024)
        )
        self.up_config = {"BLOCK_K": int4_up_block_k} if self.up_group and int4_up_block_k else None
        self.up_scale_after_dot = int4_up_scale_after_dot and bool(self.up_group)
        if mode in QUANTIZED_MODES:
            up, up_scale = pack_projection(up, self.up_group, int4_scale_method=int4_scale_method)
            down, down_scale = pack_projection(down, self.down_group, int4_scale_method=int4_scale_method)
            self.register_buffer("up_scale", up_scale, persistent=False)
            self.register_buffer("down_scale", down_scale, persistent=False)
        self.register_buffer("up", up, persistent=False)
        self.register_buffer("down", down, persistent=False)

    def forward(self, hidden_states, expert_ids, probabilities):
        scales = (self.up_scale, self.down_scale) if self.mode in QUANTIZED_MODES else None
        tune_prefill = self.tune_int4_prefill and hidden_states.shape[0] == 512 and expert_ids.shape[1] == 8
        return moe_forward(
            hidden_states, self.up, self.down, expert_ids, probabilities,
            fused_swiglu=True, route_kernel_sort=True, weight_scales=scales,
            fused_combine=self.mode == "atomic",
            combine_chunk_cols=256 if self.mode == "chunked" else None,
            activation_int8=self.mode == "w8a8",
            int4_group=self.up_group, down_int4_group=self.down_group,
            config=INT4_UP_PREFILL if tune_prefill else self.up_config,
            down_config=DEFAULT_CONFIG if tune_prefill or self.up_config else None,
            int4_up_scale_after_dot=self.up_scale_after_dot,
            single_token_gemv="ordered" if self.mode == "gemv-ordered" else self.mode == "gemv",
        )


def measure(fn, repeats):
    fn()
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    out = None
    for _ in range(repeats):
        del out
        torch.cuda.synchronize()
        start = perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated()
    return out, dict(median_ms=median(times), samples_ms=times, resident_bytes=resident,
                     peak_bytes=peak, extra_peak_bytes=peak - resident)


@torch.inference_mode()
def evaluate(model, ids, count, length):
    losses, ranks = [], []
    for index in range(count):
        x = ids[index * length:(index + 1) * length + 1].unsqueeze(0)
        out = model(input_ids=x[:, :-1], use_cache=False).logits.float()
        target = x[:, 1:]
        loss = F.cross_entropy(out.flatten(0, 1), target.flatten(), reduction="mean")
        losses.append(loss.item())
        ranks.extend(out.argmax(-1).flatten().tolist())
    nll = sum(losses) / len(losses)
    return dict(tokens=count * length, nll=nll, perplexity=math.exp(nll), argmax=ranks)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--mode", choices=("upstream", "ordered", "chunked", "atomic", "int8", "w8a8", *INT4_MODES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--int4-group", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--int4-scale-method", choices=("absmax", "mse"), default="absmax")
    parser.add_argument("--int4-up-block-k", type=int, choices=(32, 64, 128))
    parser.add_argument("--int4-up-scale-after-dot", action="store_true")
    parser.add_argument("--tune-int4-prefill", action="store_true",
                        help="Use the experimental 512-token gate/up tile on the tested Granite shape.")
    parser.add_argument("--int4-layers", type=int, nargs="+",
                        help="Zero-based layers using INT4; other expert layers use INT8.")
    parser.add_argument("--eval-chunks", type=int, default=8)
    parser.add_argument("--eval-offset", type=int, default=0, help="Token offset for the quality sample.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefill-lengths", type=int, nargs="+", default=(128, 512))
    parser.add_argument("--long-greedy", type=int, help="Also compare fixed WikiText prompts at this generation length.")
    args = parser.parse_args()
    if args.eval_chunks < 1 or args.repeats < 1 or args.eval_offset < 0:
        parser.error("positive evaluation chunks and repeats and a nonnegative evaluation offset are required")
    if min(args.prefill_lengths) < 1:
        parser.error("--prefill-lengths must be positive")
    if args.long_greedy is not None and args.long_greedy < 1:
        parser.error("--long-greedy must be positive")
    if args.int4_up_block_k and (args.mode != "int4-up" or args.int4_group % args.int4_up_block_k):
        parser.error("--int4-up-block-k requires --mode int4-up and must divide the INT4 group")
    if args.int4_up_scale_after_dot and args.int4_up_block_k != args.int4_group:
        parser.error("--int4-up-scale-after-dot requires matching --int4-up-block-k and --int4-group")
    if args.tune_int4_prefill and (args.mode != "int4-up" or args.int4_group != 64):
        parser.error("--tune-int4-prefill requires --mode int4-up --int4-group 64")
    if args.int4_scale_method != "absmax" and args.mode not in INT4_MODES:
        parser.error("--int4-scale-method mse requires an INT4 mode")
    if args.int4_layers is not None and args.mode not in INT4_MODES:
        parser.error("--int4-layers requires an INT4 mode")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print("Loading Granite MoE in", args.mode, "mode", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, local_files_only=True,
                                                 attn_implementation="sdpa").eval()
    if model.config.model_type != "granitemoe" or model.config.hidden_act != "silu":
        raise ValueError("Expected a Granite SwiGLU MoE checkpoint")
    layers = model.model.layers
    int4_layers = set()
    if args.mode in INT4_MODES:
        int4_layers = set(range(len(layers)) if args.int4_layers is None else args.int4_layers)
        if not int4_layers.issubset(range(len(layers))):
            parser.error("--int4-layers contains a layer outside this checkpoint")
    if args.mode != "upstream":
        for index, layer in enumerate(layers):
            moe = layer.block_sparse_moe
            mode = "int8" if args.mode in INT4_MODES and index not in int4_layers else args.mode
            moe.experts = ProjectExperts(moe.experts, mode, int4_group=args.int4_group,
                                         tune_int4_prefill=args.tune_int4_prefill, int4_scale_method=args.int4_scale_method,
                                         int4_up_block_k=args.int4_up_block_k,
                                         int4_up_scale_after_dot=args.int4_up_scale_after_dot)
    model.cuda()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("GPU resident after model setup:", torch.cuda.memory_allocated(), "bytes", flush=True)

    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    whole = "\n".join(t for t in texts if t)
    host_ids = tokenizer(whole, add_special_tokens=False, verbose=False)["input_ids"]
    length = 128
    stop = args.eval_offset + args.eval_chunks * length + 1
    greedy_prompts = ((0, 128), (4096, 128), (8192, 512), (12288, 512), (16384, 2048), (20480, 2048))
    required = max(stop, 768, max(args.prefill_lengths))
    if args.long_greedy:
        required = max(required, max(offset + size for offset, size in greedy_prompts))
    if len(host_ids) < required:
        raise ValueError("The corpus has too few input tokens")
    ids = torch.tensor(host_ids[:required], device="cuda")
    digest = hashlib.sha256(json.dumps(host_ids, separators=(",", ":")).encode()).hexdigest()
    result = {
        "mode": args.mode,
        **benchmark_provenance(args.model, args.corpus),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "corpus_token_hash": digest,
        "eval_token_offset": args.eval_offset,
        "expert_backend": getattr(model.config, "_experts_implementation", None),
        "model_resident_bytes": torch.cuda.memory_allocated(),
    }
    if args.mode in INT4_MODES:
        result["int4_group"] = args.int4_group
        result["int4_scale_method"] = args.int4_scale_method
        result["int4_up_block_k"] = args.int4_up_block_k
        result["int4_up_scale_after_dot"] = args.int4_up_scale_after_dot
        result["int4_layers"] = sorted(int4_layers)
        result["tune_int4_prefill"] = args.tune_int4_prefill
    result["quality"] = evaluate(model, ids[args.eval_offset:stop], args.eval_chunks, length)
    print("WikiText sample NLL:", result["quality"]["nll"], flush=True)

    result["prefill"] = {}
    for tokens in args.prefill_lengths:
        x = ids[:tokens].unsqueeze(0)
        _, perf = measure(lambda: model(input_ids=x, use_cache=True, logits_to_keep=1).logits, args.repeats)
        result["prefill"][str(tokens)] = perf
        print("Prefill", tokens, perf, flush=True)
    prompt = ids[512:640].unsqueeze(0)
    generated, perf = measure(
        lambda: model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                               max_new_tokens=12, min_new_tokens=12, pad_token_id=tokenizer.eos_token_id),
        args.repeats,
    )
    result["generation"] = dict(**perf, tokens=generated[0, prompt.shape[1]:].tolist())
    print("Generation", perf, flush=True)
    if args.long_greedy:
        result["long_greedy"] = []
        for offset, size in greedy_prompts:
            prompt = ids[offset:offset + size].unsqueeze(0)
            generated = model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                                       max_new_tokens=args.long_greedy, min_new_tokens=args.long_greedy,
                                       pad_token_id=tokenizer.eos_token_id)
            result["long_greedy"].append(dict(
                offset=offset, prompt_tokens=size, generated=generated[0, size:].tolist()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
