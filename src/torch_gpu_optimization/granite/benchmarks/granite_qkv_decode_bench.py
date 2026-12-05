"""Benchmark forced-token Granite decode with dynamic and static KV caches."""

import argparse
import csv
import hashlib
import json
from itertools import permutations
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, StaticCache

from torch_gpu_optimization.granite.benchmarks.granite_dense_int8_model import (
    CALIBRATION, HELD_OUT, Int8Projection, PackedInt8Attention, calibrate, install_int8, projections,
)
from torch_gpu_optimization.granite.granite_direct_experts import DirectExperts, install_direct_experts
from torch_gpu_optimization.granite.granite_interlayer_decode import interlayer_logits
from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance
from torch_gpu_optimization.granite.granite_rms_norm import install_decode_rms_norm
from torch_gpu_optimization.granite.granite_visible_cache import prefix_cache


STEPS = 16
MODES = ("bf16", "separate", "fused")
PREFIXES = (128, 512, 2048)
LAYOUTS = ("dynamic", "static", "prefix", "prefix-fused")


def cache_bytes(cache):
    storages = {}
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def make_cache(model, layout, length):
    if layout == "static":
        return StaticCache(config=model.config, max_cache_len=length + STEPS)
    if layout in ("prefix", "prefix-fused"):
        return prefix_cache(model.config, length + STEPS, fuse_copy=layout == "prefix-fused")
    return DynamicCache(config=model.config)


def decode_logits(model, step, cache):
    return model(input_ids=step, past_key_values=cache, use_cache=True, logits_to_keep=1).logits


def measure(model, tokens, length, layout, profile=False, *, decode=decode_logits):
    cache = make_cache(model, layout, length)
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
            output = decode(model, step, cache)
            del output
        torch.cuda.synchronize()
        decode_ms = (perf_counter() - start) * 1000 / STEPS
    finally:
        if profile:
            torch.cuda.profiler.stop()
    assert int(cache.get_seq_length()) == length + STEPS
    return prefill_ms, decode_ms, resident, prefill_peak, torch.cuda.max_memory_allocated(), cache_bytes(cache)


def check_cache(model, tokens, length, layout, steps, *, decode=decode_logits):
    cache = make_cache(model, layout, length)
    output = [decode_logits(model, tokens[:, :length], cache).cpu()]
    output.extend(decode(model, x, cache).cpu() for x in tokens[:, length:length + steps].split(1, dim=-1))
    return output


def paired_expert_modes(args):
    if not args.paired_experts:
        return ()
    if args.paired_lm_head:
        return "direct-fused-router-projection", "direct-fused-lm-head"
    if args.paired_router_projection:
        return "direct-fused-router", "direct-fused-router-projection"
    if args.paired_router:
        return "direct-fused-sum", "direct-fused-router"
    if args.paired_sum:
        return "direct-fused-down", "direct-fused-sum"
    if args.paired_down:
        return "direct-fused-gate", "direct-fused-down"
    if args.paired_gate:
        return "direct", "direct-fused-gate"
    return "batched_mm", "grouped_mm", "direct"


def paired_experts(model, ids, out, decode, select, modes):
    orders = tuple(permutations(modes))
    if len(modes) == 2:
        orders *= 3
    with (out / "latency.csv").open("w", newline="") as timing, (out / "comparison.csv").open("w", newline="") as quality:
        timings, checks = csv.writer(timing, lineterminator="\n"), csv.writer(quality, lineterminator="\n")
        timings.writerow(("offset", "expert_mode", "repeat", "prefill_ms", "decode_ms_per_token",
                          "resident_bytes", "prefill_peak_bytes", "decode_peak_bytes", "final_cache_bytes"))
        checks.writerow(("offset", "expert_mode", "step", "max_abs_logit_delta", "relative_l2",
                         "argmax_match", "exact_bits"))
        for offset in HELD_OUT:
            x = ids[offset:offset + 512 + STEPS].unsqueeze(0)
            select(modes[0])
            reference = check_cache(model, x, 512, "dynamic", STEPS, decode=decode)
            for mode in modes[1:]:
                select(mode)
                candidate = check_cache(model, x, 512, "dynamic", STEPS, decode=decode)
                for step, (ref, actual) in enumerate(zip(reference, candidate)):
                    delta = actual.float() - ref.float()
                    checks.writerow((offset, mode, step, delta.abs().max().item(),
                                     (delta.norm() / ref.float().norm()).item(),
                                     int(ref.argmax() == actual.argmax()),
                                     int(torch.equal(ref.view(torch.int16), actual.view(torch.int16)))))
            for repeat, order in enumerate(orders, 1):
                for mode in order:
                    select(mode)
                    timings.writerow((offset, mode, repeat, *measure(model, x, 512, "dynamic", decode=decode)))
            timing.flush()
            quality.flush()
            print("paired experts", offset, "timed", flush=True)



@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=LAYOUTS)
    parser.add_argument("--layouts", choices=LAYOUTS, nargs="+", default=LAYOUTS[:2])
    parser.add_argument("--prefixes", choices=PREFIXES, type=int, nargs="+", default=PREFIXES)
    parser.add_argument("--check-steps", type=int, choices=range(1, STEPS + 1), default=2)
    parser.add_argument("--fuse-projection", action="store_true")
    parser.add_argument("--fuse-rope", action="store_true")
    parser.add_argument("--fuse-rms-norm", action="store_true")
    parser.add_argument("--fuse-residual-norm", action="store_true")
    parser.add_argument("--direct-experts", action="store_true")
    parser.add_argument("--paired-experts", action="store_true")
    parser.add_argument("--paired-gate", action="store_true")
    parser.add_argument("--paired-down", action="store_true")
    parser.add_argument("--paired-sum", action="store_true")
    parser.add_argument("--paired-router", action="store_true")
    parser.add_argument("--paired-router-projection", action="store_true")
    parser.add_argument("--fuse-router-projection", action="store_true")
    parser.add_argument("--paired-lm-head", action="store_true")
    parser.add_argument("--fuse-lm-head", action="store_true")
    parser.add_argument("--fuse-expert-router", action="store_true")
    parser.add_argument("--fuse-expert-sum", action="store_true")
    parser.add_argument("--fuse-expert-down-weight", action="store_true")
    parser.add_argument("--fuse-expert-gate", action="store_true")
    parser.add_argument("--expert-backend", choices=("batched_mm",))
    parser.add_argument("--dump-logits", action="store_true")
    parser.add_argument("--interlayer", choices=("off", "control", "fused"), default="off")
    args = parser.parse_args()
    if (args.paired_gate or args.paired_down or args.paired_sum or args.paired_router or args.paired_router_projection or args.paired_lm_head) and not args.paired_experts:
        parser.error("Paired fusion timing requires --paired-experts")
    if sum((args.paired_gate, args.paired_down, args.paired_sum, args.paired_router, args.paired_router_projection, args.paired_lm_head)) > 1:
        parser.error("Select only one paired fusion comparison")
    if (args.paired_lm_head or args.fuse_lm_head) and not args.fuse_router_projection:
        parser.error("LM-head comparison requires the fused router projection")
    if (args.paired_router_projection or args.fuse_router_projection) and not args.fuse_expert_router:
        parser.error("Router projection fusion requires fused expert selection")
    if (args.paired_router or args.fuse_expert_router) and not args.fuse_expert_sum:
        parser.error("Router fusion requires the fused expert sum")
    if (args.paired_sum or args.fuse_expert_sum) and (
            args.interlayer != "fused" or not args.direct_experts or not args.fuse_expert_down_weight):
        parser.error("Expert sum fusion requires the fused interlayer and direct weighted-down paths")
    if args.fuse_expert_down_weight and not args.direct_experts:
        parser.error("Expert down-weight fusion requires --direct-experts")
    if args.fuse_expert_gate and not args.direct_experts:
        parser.error("Expert gate fusion requires --direct-experts")
    if args.paired_experts and (not args.direct_experts or args.profile):
        parser.error("Paired expert timing requires --direct-experts outside profiler mode")
    if args.direct_experts and args.expert_backend != "batched_mm":
        parser.error("Direct expert comparison requires --expert-backend batched_mm")
    if args.interlayer != "off" and not args.fuse_residual_norm:
        parser.error("The interlayer loop requires --fuse-residual-norm")
    if args.fuse_residual_norm and not args.fuse_rms_norm:
        parser.error("Residual fusion requires --fuse-rms-norm")
    if args.fuse_rope and args.mode != "fused":
        parser.error("RoPE fusion requires packed INT8 attention")
    if args.fuse_projection and args.mode == "bf16":
        parser.error("Projection fusion requires an INT8 mode")
    if len(set(args.layouts)) != len(args.layouts):
        parser.error("--layouts must contain distinct values")
    decode = decode_logits
    expert_sum = args.fuse_expert_sum
    fused_router = args.fuse_expert_router
    router_projection = args.fuse_router_projection
    fused_head = args.fuse_lm_head
    if args.interlayer != "off":
        def decode(model, step, cache):
            return interlayer_logits(model, step, cache, fuse=args.interlayer == "fused", expert_sum=expert_sum,
                                     fused_router=fused_router, router_projection=router_projection,
                                     fused_head=fused_head)
    decode_backend = args.expert_backend
    if decode_backend:
        step_implementation = decode

        def decode(model, step, cache):
            previous = model.config._experts_implementation
            model.config._experts_implementation = decode_backend
            try:
                return step_implementation(model, step, cache)
            finally:
                model.config._experts_implementation = previous

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    tokens = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    if len(tokens) < max(HELD_OUT) + max(PREFIXES) + STEPS:
        raise ValueError("Corpus is shorter than the requested test windows")
    ids = torch.tensor(tokens, device="cuda")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).eval().cuda()
    if args.mode != "bf16":
        targets = projections(model)
        maxima = calibrate(model, ids, targets)
        install_int8(model, targets, maxima, args.mode)
        del maxima, targets
    if args.fuse_projection:
        for module in model.modules():
            if isinstance(module, Int8Projection):
                module.fuse_single = True
    if args.fuse_rope:
        for module in model.modules():
            if isinstance(module, PackedInt8Attention):
                module.fuse_rope = True
    if args.fuse_rms_norm:
        install_decode_rms_norm(model, fuse_residual=args.fuse_residual_norm)
    if args.direct_experts:
        install_direct_experts(model)
        for expert in model.modules():
            if isinstance(expert, DirectExperts):
                expert.fuse_gate = args.fuse_expert_gate
                expert.fuse_down_weight = args.fuse_expert_down_weight
    torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    reference_layout = "dynamic" if "dynamic" in args.layouts or "prefix" not in args.layouts else "prefix"
    expert_modes = paired_expert_modes(args)
    env = benchmark_provenance(args.model, args.corpus)
    env.update(mode=args.mode, phase=args.phase, calibration_offsets=CALIBRATION, evaluation_offsets=HELD_OUT,
               token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
               steps=STEPS, check_steps=args.check_steps, reference_layout=reference_layout,
               measured_layouts=args.layouts, fuse_projection=args.fuse_projection,
               fuse_rope=args.fuse_rope, fuse_rms_norm=args.fuse_rms_norm,
               fuse_residual_norm=args.fuse_residual_norm, interlayer=args.interlayer, direct_experts=args.direct_experts,
               prefill_expert_backend=model.config._experts_implementation,
               decode_expert_backend=args.expert_backend or model.config._experts_implementation,
               paired_experts=args.paired_experts, paired_gate=args.paired_gate, paired_down=args.paired_down, paired_sum=args.paired_sum, expert_modes=expert_modes,
               fuse_expert_sum=args.fuse_expert_sum, paired_router=args.paired_router,
               fuse_expert_router=args.fuse_expert_router, paired_router_projection=args.paired_router_projection,
               fuse_router_projection=args.fuse_router_projection, paired_lm_head=args.paired_lm_head,
               fuse_lm_head=args.fuse_lm_head,
               fuse_expert_gate=args.fuse_expert_gate, fuse_expert_down_weight=args.fuse_expert_down_weight, torch=str(torch.__version__), dtype="bfloat16", attention="sdpa")
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")

    if args.paired_experts:
        experts = [module for module in model.modules() if isinstance(module, DirectExperts)]

        def select(mode):
            nonlocal decode_backend, expert_sum, fused_router, router_projection, fused_head
            fused_head = mode == "direct-fused-lm-head"
            router_projection = fused_head or mode == "direct-fused-router-projection"
            fused_router = router_projection or mode == "direct-fused-router"
            expert_sum = fused_router or mode == "direct-fused-sum"
            decode_backend = "grouped_mm" if mode == "grouped_mm" else "batched_mm"
            down_weight = expert_sum or mode == "direct-fused-down"
            gate = down_weight or mode == "direct-fused-gate"
            for expert in experts:
                expert.enabled = gate or mode == "direct"
                expert.fuse_gate = gate
                expert.fuse_down_weight = down_weight

        paired_experts(model, ids, args.out, decode, select, expert_modes)
        return
    if args.profile:
        x = ids[HELD_OUT[0]:HELD_OUT[0] + 512 + STEPS].unsqueeze(0)
        measure(model, x, 512, args.profile, decode=decode)
        measure(model, x, 512, args.profile, profile=True, decode=decode)
        return
    with (args.out / "latency.csv").open("w", newline="") as f, (args.out / "cache-check.csv").open("w", newline="") as g:
        timing, quality = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        timing.writerow(("offset", "prefix", "cache", "repeat", "prefill_ms", "decode_ms_per_token",
                         "resident_bytes", "prefill_peak_bytes", "decode_peak_bytes", "final_cache_bytes"))
        quality.writerow(("offset", "prefix", "cache", "step", "max_abs_logit_delta", "relative_l2", "argmax_match"))
        hashes, logits = {}, {}
        for length in args.prefixes:
            for offset in HELD_OUT:
                x = ids[offset:offset + length + STEPS].unsqueeze(0)
                reference = check_cache(model, x, length, reference_layout, args.check_steps, decode=decode)
                hashes[f"{offset}/{length}"] = [
                    hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                    for tensor in reference
                ]
                if args.dump_logits:
                    logits[f"{offset}/{length}"] = torch.cat(reference)
                for layout in args.layouts:
                    if layout == reference_layout:
                        continue
                    other = check_cache(model, x, length, layout, args.check_steps, decode=decode)
                    for step, (ref, actual) in enumerate(zip(reference, other)):
                        delta = actual.float() - ref.float()
                        quality.writerow((offset, length, layout, step, delta.abs().max().item(),
                                          (delta.norm() / ref.float().norm()).item(),
                                          int(ref.argmax() == actual.argmax())))
                for repeat in range(max(2, len(args.layouts))):
                    start = (args.phase + repeat) % len(args.layouts)
                    ordered = args.layouts[start:] + args.layouts[:start]
                    for layout in ordered:
                        timing.writerow((offset, length, layout, repeat + 1, *measure(model, x, length, layout, decode=decode)))
                f.flush()
                g.flush()
            print(args.mode, length, "timed", flush=True)
        (args.out / "logit-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
        if args.dump_logits:
            torch.save(logits, args.out / "logits.pt")


if __name__ == "__main__":
    main()
