"""Evaluate dense INT8 kernels on recorded Granite attention inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_int8 import linear_int8, quantize_rows_int8
from torch_gpu_optimization.linear.linear_int8_block import block_linear
from torch_gpu_optimization.linear.benchmarks.linear_int8_block_bench import quantize_groups
from torch_gpu_optimization.linear.benchmarks.linear_int8_dynamic_bench import torch_quantize


WINDOW = 512
CALIBRATION = (0, 4096)
HELD_OUT = (16384, 32768, 49152)
METHODS = ("bf16", "rowwise", "activation-group", "both-grouped", "both-grouped-packed", "smooth")


def record_inputs(model, tokens):
    names = dict(model.named_modules())
    layers = model.config.num_hidden_layers
    weights, inputs, hooks = {}, {}, []

    def record(name):
        def hook(module, args):
            x = args[0].reshape(-1, args[0].shape[-1])
            if x.shape != (WINDOW, module.in_features) or x.dtype != torch.bfloat16:
                raise RuntimeError(f"Unexpected captured input shape or dtype: {name}")
            inputs[name].append(x.clone())
        return hook

    for layer in sorted({0, layers // 2, layers - 1}):
        for proj in ("q_proj", "o_proj"):
            path = f"model.layers.{layer}.self_attn.{proj}"
            module = names[path]
            if module.bias is not None or module.in_features % 128:
                raise ValueError(f"Expected bias-free projection with width divisible by 128: {path}")
            weights[path] = module.weight.detach()
            inputs[path] = []
            hooks.append(module.register_forward_pre_hook(record(path)))
    try:
        for index, offset in enumerate((*CALIBRATION, *HELD_OUT), 1):
            model(input_ids=tokens[offset:offset + WINDOW].unsqueeze(0), use_cache=False, logits_to_keep=1)
            if any(len(rows) != index for rows in inputs.values()):
                raise RuntimeError("Each projection must be observed exactly once per token window")
    finally:
        for hook in hooks:
            hook.remove()
    return weights, inputs


def prepare(w, calibration):
    qw, sw = torch_quantize(w)
    gw, gs = quantize_groups(w, 128)
    packed = gs.T.contiguous()
    w32 = w.float()
    amax = calibration.float().abs().amax(0).clamp_min(1e-5)
    wmax = w32.abs().amax(0).clamp_min(1e-5)
    factor = amax.sqrt() / wmax.sqrt()
    inverse = factor.reciprocal()
    sqw, ssw = torch_quantize(w32 * factor)
    bias = torch.zeros(w.shape[0], device=w.device)

    def tile(x):
        return (16, 64, 64) if x.shape[0] <= 16 else (64, 64, 64)

    def rowwise(x):
        q, s = quantize_rows_int8(x)
        return linear_int8(q, qw, s, sw, bias, tile=tile(x))

    def activation_group(x):
        q, s = quantize_groups(x, 128)
        return block_linear(q, qw, s, sw, tile=tile(x)[:2], rowwise_weights=True)

    def both_group(x):
        q, s = quantize_groups(x, 128)
        return block_linear(q, gw, s, gs, tile=tile(x)[:2])

    def both_group_packed(x):
        q, s = quantize_groups(x, 128)
        return block_linear(q, gw, s, packed, tile=tile(x)[:2], transposed_scales=True)

    def smooth(x):
        q, s = quantize_rows_int8(x, inverse_channel_scale=inverse)
        return linear_int8(q, sqw, s, ssw, bias, tile=tile(x))

    return {"bf16": lambda x: torch.nn.functional.linear(x, w), "rowwise": rowwise,
            "activation-group": activation_group, "both-grouped": both_group,
            "both-grouped-packed": both_group_packed, "smooth": smooth}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=METHODS)
    cli = parser.parse_args()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = AutoModelForCausalLM.from_pretrained(
        cli.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(cli.model, local_files_only=True)
    texts = pq.read_table(cli.corpus, columns=["text"])["text"].to_pylist()
    ids = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    if len(ids) < max(HELD_OUT) + WINDOW:
        raise ValueError("Corpus is shorter than the evaluation windows")
    weights, inputs = record_inputs(model, torch.tensor(ids, device="cuda"))
    del model
    torch.cuda.empty_cache()
    cli.out.mkdir(parents=True, exist_ok=True)
    environment = benchmark_provenance(cli.model, cli.corpus)
    environment.update(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       phase=cli.phase, calibration_offsets=CALIBRATION, held_out_offsets=HELD_OUT,
                       window=WINDOW, token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    (cli.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (cli.out / "accuracy.csv").open("w", newline="") as f, (cli.out / "latency.csv").open("w", newline="") as g:
        errors, timings = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        errors.writerow(("layer", "offset", "rows", "method", "relative_l2_bf16", "max_abs_bf16"))
        timings.writerow(("layer", "rows", "method", "clock", "repeat", "us", "peak_allocated_delta_bytes"))
        for name, w in weights.items():
            activations = inputs[name]
            calibration = torch.cat(activations[:len(CALIBRATION)])
            methods = prepare(w, calibration)
            held_out = activations[len(CALIBRATION):]
            if cli.profile:
                x = held_out[cli.phase % len(held_out)]
                call = methods[cli.profile]
                call(x)
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                try:
                    for _ in range(32):
                        call(x)
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.profiler.stop()
                return
            for offset, activations_window in zip(HELD_OUT, held_out):
                for m in (16, WINDOW):
                    x = activations_window[:m].contiguous()
                    ref = methods["bf16"](x).float()
                    torch.testing.assert_close(methods["both-grouped"](x), methods["both-grouped-packed"](x),
                                               atol=0, rtol=0)
                    for mode in METHODS[1:]:
                        delta = methods[mode](x).float() - ref
                        errors.writerow((name, offset, m, mode, (delta.norm() / ref.norm()).item(),
                                         delta.abs().max().item()))
            for m in (16, WINDOW):
                x = held_out[cli.phase % len(held_out)][:m].contiguous()
                peaks = {}
                for mode, fn in methods.items():
                    torch.cuda.synchronize()
                    baseline = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    output = fn(x)
                    torch.cuda.synchronize()
                    peaks[mode] = torch.cuda.max_memory_allocated() - baseline
                    del output
                graphs = {mode: capture(lambda fn=fn: fn(x)) for mode, fn in methods.items()}
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(len(METHODS)):
                        i = (repeat + cli.phase) % len(METHODS)
                        for mode in METHODS[i:] + METHODS[:i]:
                            call = graphs[mode].replay if clock == "graph-gpu" else lambda: methods[mode](x)
                            us = sample(call, clock, 12, start, end)
                            timings.writerow((name, m, mode, clock, repeat + 1, round(us, 4), peaks[mode]))
            f.flush()
            g.flush()
            print(name, "passed", flush=True)


if __name__ == "__main__":
    main()
