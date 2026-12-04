"""Compare W8A16 MoE tiles on synthetic routing and the pinned Granite model."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from granite_model_bench import ProjectExperts
from granite_prepare import benchmark_provenance
from moe_forward import moe_forward
from moe_int8_tile_tune import config, inputs, TILES
from moe_quantization import quantize_expert_weights


LENGTHS = (128, 512, 2048)
OFFSETS = (0, 4096, 8192, 12288)
TILE_INDICES = (3, 4, 8, 9, 10)
TILE_OPTIONS = {"default": None, "auto": None,
                **{f"tile-{index}": config(TILES[index]) for index in TILE_INDICES}}


class PrefillExperts(ProjectExperts):
    def forward(self, hidden_states, expert_ids, probabilities):
        return moe_forward(hidden_states, self.up, self.down, expert_ids, probabilities,
                           fused_swiglu=True, route_kernel_sort=True,
                           weight_scales=(self.up_scale, self.down_scale),
                           auto_int8_tiles=self.mode == "auto", config=TILE_OPTIONS[self.mode])


def compare(methods, repeats, clock, phase):
    samples = {name: [] for name in methods}
    names = tuple(methods)
    for repeat in range(repeats):
        shift = (phase + repeat) % len(names)
        for name in names[shift:] + names[:shift]:
            samples[name].append(clock(methods[name]))
    return samples


def graph_clock(methods):
    graphs = {}
    for name, method in methods.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = method()
        graphs[name] = (graph, output)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def clock(name):
        graph, _ = graphs[name]
        start.record()
        for _ in range(8):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 8

    return {name: partial(clock, name) for name in graphs}


def synthetic(out, repeats, phase):
    for experts, hidden, intermediate, top_k in ((32, 512, 1024, 4), (32, 1024, 512, 8)):
        torch.manual_seed(751)
        up, up_scale = quantize_expert_weights(
            (torch.randn(experts, intermediate * 2, hidden, device="cuda", dtype=torch.float16)
             * hidden**-0.5).transpose(-1, -2))
        down, down_scale = quantize_expert_weights(
            (torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.float16)
             * intermediate**-0.5).transpose(-1, -2))
        for tokens in LENGTHS:
            for skew in (False, True):
                a, ids, p = inputs(tokens, top_k, skew, 751 + phase, experts, hidden)
                methods = {
                    name: partial(moe_forward, a, up, down, ids, p, fused_swiglu=True,
                                  route_kernel_sort=True, weight_scales=(up_scale, down_scale),
                                  auto_int8_tiles=name == "auto", config=tile)
                    for name, tile in TILE_OPTIONS.items()
                }
                expected = methods["default"]()
                for method in methods.values():
                    torch.testing.assert_close(method(), expected, rtol=0.025, atol=0.006)
                torch.cuda.synchronize()
                samples = compare(graph_clock(methods), repeats, lambda fn: fn(), phase)
                for name, values in samples.items():
                    for run, time in enumerate(values, 1):
                        out.writerow((hidden, intermediate, top_k, tokens, "skewed" if skew else "balanced",
                                      name, run, round(time, 6)))
                print("Synthetic", hidden, tokens, "skewed" if skew else "balanced",
                      {name: round(median(times), 4) for name, times in samples.items()}, flush=True)


def real(args, latency, quality):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa").eval()
    if model.config.model_type != "granitemoe" or model.config.hidden_act != "silu":
        raise ValueError("Expected a Granite SwiGLU MoE checkpoint")
    experts = []
    for layer in model.model.layers:
        moe = layer.block_sparse_moe
        moe.experts = PrefillExperts(moe.experts, "int8")
        experts.append(moe.experts)
    model.cuda()
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    ids = tokenizer("\n".join(text for text in texts if text), add_special_tokens=False,
                    verbose=False)["input_ids"]
    corpus = torch.tensor(ids, device="cuda")
    metadata = benchmark_provenance(args.model, args.corpus)
    metadata.update(device=torch.cuda.get_device_name(), torch=str(torch.__version__), tiles=TILE_OPTIONS,
                    repeats=args.repeats, phase=args.phase, lengths=LENGTHS, offsets=OFFSETS,
                    selected_tiles=args.tiles,
                    corpus_token_hash=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def clock(method):
        torch.cuda.synchronize()
        start = perf_counter()
        output = method()
        torch.cuda.synchronize()
        return (perf_counter() - start) * 1000

    for tokens in LENGTHS:
        for offset in OFFSETS:
            prompt = corpus[offset:offset + tokens].unsqueeze(0)

            def prefill(tile):
                for expert in experts:
                    expert.mode = tile
                return model(input_ids=prompt, use_cache=True, logits_to_keep=1).logits

            methods = {name: partial(prefill, name) for name in ("default", "auto", *args.tiles)}
            expected = methods["default"]().float()
            for name, method in methods.items():
                logits = method().float()
                diff = logits - expected
                quality.writerow((tokens, offset, name, logits.argmax().item(), expected.argmax().item(),
                                  diff.abs().max().item(), (diff.norm() / expected.norm()).item()))
            samples = compare(methods, args.repeats, clock, args.phase)
            for name, values in samples.items():
                for run, time in enumerate(values, 1):
                    latency.writerow((tokens, offset, name, run, round(time, 5)))
            print("Granite", tokens, offset, {name: round(median(v), 3) for name, v in samples.items()}, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("synthetic", "real"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--tiles", nargs="+", choices=tuple(TILE_OPTIONS)[2:], default=list(TILE_OPTIONS)[2:])
    args = parser.parse_args()
    if args.repeats < 1 or (args.stage == "real" and (args.model is None or args.corpus is None)):
        parser.error("positive repeats and both model and corpus for the real stage are required")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if args.stage == "synthetic":
        with (args.out / "synthetic.csv").open("w", newline="") as sink:
            writer = csv.writer(sink, lineterminator="\n")
            writer.writerow(("hidden", "intermediate", "top_k", "tokens", "routing", "tile", "repeat", "gpu_ms"))
            synthetic(writer, args.repeats, args.phase)
    else:
        with ((args.out / "latency.csv").open("w", newline="") as timings,
              (args.out / "quality.csv").open("w", newline="") as accuracy):
            latency = csv.writer(timings, lineterminator="\n")
            quality = csv.writer(accuracy, lineterminator="\n")
            latency.writerow(("tokens", "offset", "tile", "repeat", "wall_ms"))
            quality.writerow(("tokens", "offset", "tile", "argmax", "default_argmax", "max_abs_error", "relative_l2"))
            real(args, latency, quality)


if __name__ == "__main__":
    main()
