"""Benchmark forced-token Granite decode with dynamic and static KV caches."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, StaticCache

from granite_dense_int8_model import CALIBRATION, HELD_OUT, calibrate, install_int8, projections
from granite_prepare import benchmark_provenance


STEPS = 16
MODES = ("bf16", "separate", "fused")
PREFIXES = (128, 512, 2048)
LAYOUTS = ("dynamic", "static")


def cache_bytes(cache):
    storages = {}
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def measure(model, tokens, length, layout, profile=False):
    if layout == "static":
        cache = StaticCache(config=model.config, max_cache_len=length + STEPS)
    else:
        cache = DynamicCache(config=model.config)
    prompt = tokens[:, :length]
    steps = tokens[:, length:].split(1, dim=-1)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    output = model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_ms = (perf_counter() - start) * 1000
    assert output.past_key_values is cache
    del output
    prefill_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if profile:
        torch.cuda.profiler.start()
    try:
        start = perf_counter()
        for step in steps:
            output = model(input_ids=step, past_key_values=cache, use_cache=True, logits_to_keep=1)
            del output
        torch.cuda.synchronize()
        decode_ms = (perf_counter() - start) * 1000 / STEPS
    finally:
        if profile:
            torch.cuda.profiler.stop()
    assert int(cache.get_seq_length()) == length + STEPS
    return prefill_ms, decode_ms, resident, prefill_peak, torch.cuda.max_memory_allocated(), cache_bytes(cache)


def check_cache(model, tokens, length, layout):
    cache = (StaticCache(config=model.config, max_cache_len=length + STEPS) if layout == "static"
             else DynamicCache(config=model.config))
    inputs = [tokens[:, :length], *tokens[:, length:length + 2].split(1, dim=-1)]
    return [model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits.cpu()
            for x in inputs]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=LAYOUTS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    tokens = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    if len(tokens) < max(HELD_OUT) + max(PREFIXES) + STEPS:
        raise ValueError("Corpus is shorter than the requested test windows")
    ids = torch.tensor(tokens, device="cuda")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").eval().cuda()
    if args.mode != "bf16":
        targets = projections(model)
        maxima = calibrate(model, ids, targets)
        install_int8(model, targets, maxima, args.mode)
        del maxima, targets
    torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    env = benchmark_provenance(args.model, args.corpus)
    env.update(mode=args.mode, phase=args.phase, calibration_offsets=CALIBRATION, evaluation_offsets=HELD_OUT,
               token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
               steps=STEPS, torch=str(torch.__version__), dtype="bfloat16", attention="sdpa")
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")

    if args.profile:
        x = ids[HELD_OUT[0]:HELD_OUT[0] + 512 + STEPS].unsqueeze(0)
        measure(model, x, 512, args.profile)
        measure(model, x, 512, args.profile, profile=True)
        return
    with (args.out / "latency.csv").open("w", newline="") as f, (args.out / "cache-check.csv").open("w", newline="") as g:
        timing, quality = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        timing.writerow(("offset", "prefix", "cache", "repeat", "prefill_ms", "decode_ms_per_token",
                         "resident_bytes", "prefill_peak_bytes", "decode_peak_bytes", "final_cache_bytes"))
        quality.writerow(("offset", "prefix", "step", "max_abs_logit_delta", "relative_l2", "argmax_match"))
        for length in PREFIXES:
            for offset in HELD_OUT:
                x = ids[offset:offset + length + STEPS].unsqueeze(0)
                dynamic, static = [check_cache(model, x, length, layout) for layout in LAYOUTS]
                for step, (ref, other) in enumerate(zip(dynamic, static)):
                    delta = other.float() - ref.float()
                    quality.writerow((offset, length, step, delta.abs().max().item(),
                                      (delta.norm() / ref.float().norm()).item(),
                                      int(ref.argmax() == other.argmax())))
                for repeat in range(2):
                    ordered = LAYOUTS if (args.phase + repeat) % 2 == 0 else LAYOUTS[::-1]
                    for layout in ordered:
                        timing.writerow((offset, length, layout, repeat + 1, *measure(model, x, length, layout)))
                f.flush()
                g.flush()
            print(args.mode, length, "timed", flush=True)


if __name__ == "__main__":
    main()
