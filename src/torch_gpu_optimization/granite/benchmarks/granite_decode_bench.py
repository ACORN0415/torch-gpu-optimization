"""Measure Granite first-token latency, cached decode, and expert GPU kernels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_gpu_optimization.granite import granite_decode_gemv
from torch_gpu_optimization.moe import moe_forward
from torch_gpu_optimization.granite.benchmarks.granite_model_bench import ProjectExperts
from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance
from torch_gpu_optimization.moe.moe_quantization import quantize_activation_rows


LENGTHS = (128, 512, 2048)
OFFSETS = (0, 4096, 8192, 12288)
NEW_TOKENS = 12
MODES = ("int8", "w8a8", "w8a8-prefill")


def set_phase(experts, mode, prefill):
    expert_mode = "w8a8" if mode == "w8a8" or (mode == "w8a8-prefill" and prefill) else "int8"
    if mode in ("gemv", "gemv-ordered") and not prefill:
        expert_mode = mode
    for expert in experts:
        expert.mode = expert_mode


def prefill(model, prompt):
    return model(input_ids=prompt, use_cache=True, logits_to_keep=1)


def decode(model, token, cache):
    return model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)


def timed_trial(model, experts, mode, prompt, targets, checkpoints):
    set_phase(experts, mode, prefill=True)
    torch.cuda.synchronize()
    start = perf_counter()
    out = prefill(model, prompt)
    out.logits.argmax(dim=-1)
    torch.cuda.synchronize()
    first_ms = (perf_counter() - start) * 1e3

    set_phase(experts, mode, prefill=False)
    cache = out.past_key_values
    samples = []
    next_checkpoint = iter(checkpoints)
    checkpoint = next(next_checkpoint)
    start = perf_counter()
    # Use the same forced continuation for every mode, even if greedy choices differ.
    for step in range(1, checkpoints[-1] + 1):
        out = decode(model, targets[:, step - 1:step], cache)
        out.logits.argmax(dim=-1)
        if step == checkpoint:
            torch.cuda.synchronize()
            samples.append((perf_counter() - start) * 1e3 / step)
            checkpoint = next(next_checkpoint, None)
    return first_ms, samples


def evaluate(model, experts, mode, prompt, targets):
    set_phase(experts, mode, prefill=True)
    out = prefill(model, prompt)
    cache = out.past_key_values
    logits = [out.logits]
    set_phase(experts, mode, prefill=False)
    for index in range(targets.shape[1] - 1):
        out = decode(model, targets[:, index:index + 1], cache)
        logits.append(out.logits)
    logits = torch.cat(logits, dim=1).float()
    nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item()
    return nll, logits


def greedy_tokens(model, experts, mode, prompt, count):
    set_phase(experts, mode, prefill=True)
    out = prefill(model, prompt)
    cache = out.past_key_values
    tokens = [out.logits[:, -1].argmax(dim=-1, keepdim=True)]
    set_phase(experts, mode, prefill=False)
    for _ in range(count - 1):
        out = decode(model, tokens[-1], cache)
        tokens.append(out.logits[:, -1].argmax(dim=-1, keepdim=True))
    return torch.cat(tokens, dim=1).flatten().tolist()


def verify_decode_dispatch(model, experts, mode, prompt, token):
    """Count the projection and routing calls for one untimed cached step."""
    set_phase(experts, mode, prefill=True)
    cache = prefill(model, prompt).past_key_values
    set_phase(experts, mode, prefill=False)
    with (patch.object(granite_decode_gemv, "project", wraps=granite_decode_gemv.project) as reduction,
          patch.object(granite_decode_gemv, "ordered_project", wraps=granite_decode_gemv.ordered_project) as ordered,
          patch.object(moe_forward, "prepare_route", wraps=moe_forward.prepare_route) as grouped):
        decode(model, token, cache)
        torch.cuda.synchronize()

    layers = len(experts)
    counts = dict(grouped_routes=grouped.call_count, reduction_projections=reduction.call_count,
                  ordered_projections=ordered.call_count)
    expected = {
        "int8": (layers, 0, 0),
        "gemv": (0, 2 * layers, 0),
        "gemv-ordered": (0, 0, 2 * layers),
    }[mode]
    if tuple(counts.values()) != expected:
        raise RuntimeError(f"Unexpected cached decode dispatch for {mode}: {counts}, expected {expected}")
    return counts


def profile_decode(model, experts, mode, prompts, out_dir):
    def profiled_quantize(activations):
        with record_function("activation_quant_host"):
            return quantize_activation_rows(activations)

    kernels = {}
    host_count, host_us = 0, 0.0
    for prompt, targets in prompts:
        set_phase(experts, mode, prefill=True)
        cache = prefill(model, prompt).past_key_values
        set_phase(experts, mode, prefill=False)
        decode(model, targets[:, :1], cache)
        torch.cuda.synchronize()
        with (patch.object(moe_forward, "quantize_activation_rows", profiled_quantize),
              profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace):
            for index in range(1, 5):
                decode(model, targets[:, index:index + 1], cache).logits.argmax(dim=-1)
            torch.cuda.synchronize()
        for event in trace.events():
            if event.name == "activation_quant_host":
                if event.device_type == torch.autograd.DeviceType.CPU:
                    host_count += 1
                    host_us += event.cpu_time_total
                continue
            if event.device_type != torch.autograd.DeviceType.CUDA:
                continue
            name = event.name
            key = (mode, name)
            count, us = kernels.get(key, (0, 0.0))
            kernels[key] = (count + 1, us + event.time_range.elapsed_us())
    steps = 4 * len(prompts)
    with (out_dir / f"{mode}-kernels.csv").open("w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("mode", "decode_steps", "kernel", "calls", "gpu_us"))
        for (mode, name), (count, us) in sorted(kernels.items(), key=lambda row: -row[1][1]):
            writer.writerow((mode, steps, name, count, round(us, 2)))
    (out_dir / f"{mode}-quant-host.json").write_text(json.dumps(
        dict(mode=mode, decode_steps=steps, calls=host_count, summed_cpu_us=round(host_us, 2)),
        indent=2) + "\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--gemv", action="store_true", help="Compare one-token GEMV against W8A16.")
    parser.add_argument("--ordered-gemv", action="store_true", help="Include the ordered-accumulation GEMV.")
    parser.add_argument("--greedy", action="store_true", help="Also record free-running greedy continuations.")
    parser.add_argument("--greedy-tokens", type=int, default=NEW_TOKENS,
                        help="Number of free-running tokens per prompt with --greedy.")
    parser.add_argument("--quality-tokens", type=int, default=NEW_TOKENS,
                        help="Number of teacher-forced tokens per prompt for logit comparisons.")
    parser.add_argument("--compare-ordered", action="store_true", help="Compare grouped W8A16 and ordered GEMV only.")
    parser.add_argument("--decode-steps", type=int, nargs="+",
                        help="Record cumulative latency at these cached decode steps.")
    parser.add_argument("--reverse-first", action="store_true", help="Reverse mode order at the first prompt.")
    args = parser.parse_args()
    checkpoints = tuple(sorted(set(args.decode_steps or [NEW_TOKENS - 1])))
    if checkpoints[0] < 1 or (args.profile and checkpoints[-1] < 5):
        parser.error("decode steps must be positive and include at least five steps for profiling")
    if args.compare_ordered and (args.gemv or args.ordered_gemv):
        parser.error("--compare-ordered cannot be combined with --gemv or --ordered-gemv")
    verify_dispatch = args.gemv or args.ordered_gemv or args.compare_ordered
    if args.quality_tokens < 1:
        parser.error("--quality-tokens must be positive")
    if args.greedy_tokens < 1:
        parser.error("--greedy-tokens must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa").eval()
    if model.config.model_type != "granitemoe" or model.config.hidden_act != "silu":
        raise ValueError("Expected a Granite SwiGLU MoE checkpoint")
    experts = []
    for layer in model.model.layers:
        moe = layer.block_sparse_moe
        moe.experts = ProjectExperts(moe.experts, "int8")
        experts.append(moe.experts)
    model.cuda()
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    ids = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    if len(ids) < max(OFFSETS) + max(LENGTHS) + max(checkpoints[-1], args.quality_tokens):
        raise ValueError("The corpus has too few input tokens")
    corpus = torch.tensor(ids, device="cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    **benchmark_provenance(args.model, args.corpus),
                    corpus_token_hash=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                    offsets=OFFSETS, lengths=LENGTHS, new_tokens=NEW_TOKENS, repeats=args.repeats)
    if args.decode_steps is not None:
        metadata["timing_decode_steps"] = checkpoints
        metadata["reverse_first"] = args.reverse_first
    if args.quality_tokens != NEW_TOKENS:
        metadata["quality_tokens"] = args.quality_tokens
    if args.greedy:
        metadata["greedy_tokens"] = args.greedy_tokens
    profiles = []
    quality = []
    greedy = []
    dispatch = []
    modes = MODES
    if args.compare_ordered:
        modes = ("int8", "gemv-ordered")
    elif args.ordered_gemv:
        modes = ("int8", "gemv", "gemv-ordered")
    elif args.gemv:
        modes = ("int8", "gemv")
    metadata["modes"] = modes
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.out / "latency.csv").open("w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        header = ("prompt_offset", "prompt_tokens", "repeat", "mode", "first_ms", "decode_ms_per_token")
        writer.writerow(header if args.decode_steps is None else (*header, "decode_steps"))
        for length_index, length in enumerate(LENGTHS):
            for offset_index, offset in enumerate(OFFSETS):
                prompt = corpus[offset:offset + length].unsqueeze(0)
                start = offset + length
                targets = corpus[start:start + checkpoints[-1]].unsqueeze(0)
                quality_targets = corpus[start:start + args.quality_tokens].unsqueeze(0)
                if length == 512:
                    profiles.append((prompt, targets))
                timings = {mode: [] for mode in modes}
                for mode in modes:
                    if verify_dispatch:
                        counts = verify_decode_dispatch(model, experts, mode, prompt, targets[:, :1])
                        dispatch.append(dict(mode=mode, prompt_offset=offset, prompt_tokens=length, **counts))
                    if args.decode_steps is None:
                        timed_trial(model, experts, mode, prompt, targets, checkpoints)
                    if args.greedy:
                        greedy.append(dict(mode=mode, prompt_offset=offset, prompt_tokens=length,
                                           tokens=greedy_tokens(model, experts, mode, prompt, args.greedy_tokens)))
                    nll, logits = evaluate(model, experts, mode, prompt, quality_targets)
                    if mode == "int8":
                        reference = logits
                    diff = logits - reference
                    quality.append(dict(mode=mode, prompt_offset=offset, prompt_tokens=length,
                                        nll=nll, argmax=logits.argmax(dim=-1).flatten().tolist(),
                                        max_abs_error=diff.abs().max().item(),
                                        relative_l2_error=(diff.norm() / reference.norm()).item()))
                for repeat in range(args.repeats):
                    rotation = repeat
                    if args.decode_steps is not None or args.reverse_first:
                        rotation += length_index * len(OFFSETS) + offset_index + args.reverse_first
                    rotation %= len(modes)
                    for mode in modes[rotation:] + modes[:rotation]:
                        first, samples = timed_trial(model, experts, mode, prompt, targets, checkpoints)
                        timings[mode].append((first, *samples))
                        for checkpoint, sample in zip(checkpoints, samples, strict=True):
                            row = (offset, length, repeat + 1, mode, round(first, 4), round(sample, 4))
                            writer.writerow(row if args.decode_steps is None else (*row, checkpoint))
                for mode, rows in timings.items():
                    print(length, offset, mode, *(round(median(column), 3) for column in zip(*rows)), flush=True)
                sink.flush()
    (args.out / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    if args.greedy:
        (args.out / "greedy.json").write_text(json.dumps(greedy, indent=2) + "\n")
    if dispatch:
        (args.out / "dispatch.json").write_text(json.dumps(dispatch, indent=2) + "\n")
    if args.profile:
        for mode in (modes if verify_dispatch else ("int8", "w8a8")):
            profile_decode(model, experts, mode, profiles, args.out)


if __name__ == "__main__":
    main()
