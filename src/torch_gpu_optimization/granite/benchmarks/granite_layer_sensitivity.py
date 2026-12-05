"""Rank Granite gate/up layers by isolated INT4 impact and test the ranking on new tokens."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_gpu_optimization.granite.benchmarks.granite_model_bench import ProjectExperts, evaluate, pack_projection
from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance


def bytes_used(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration-offsets", type=int, nargs="+", default=(24576, 28672))
    parser.add_argument("--calibration-chunks", type=int, default=8)
    parser.add_argument("--test-offset", type=int, default=32768)
    parser.add_argument("--test-chunks", type=int, default=64)
    args = parser.parse_args()
    length = 128
    if min(args.calibration_chunks, args.test_chunks) < 1 or min(*args.calibration_offsets, args.test_offset) < 0:
        parser.error("offsets must be nonnegative and evaluation chunk counts positive")
    windows = sorted([(x, x + args.calibration_chunks * length) for x in args.calibration_offsets]
                     + [(args.test_offset, args.test_offset + args.test_chunks * length)])
    if any(b[0] < a[1] for a, b in zip(windows, windows[1:])):
        parser.error("calibration and test targets must be disjoint")

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa").eval()
    if model.config.model_type != "granitemoe" or model.config.hidden_act != "silu":
        raise ValueError("Expected a Granite SwiGLU MoE checkpoint")
    int8 = []
    int4 = []
    for layer in model.model.layers:
        moe = layer.block_sparse_moe
        original = moe.experts
        int4.append(pack_projection(original.gate_up_proj.detach().transpose(-1, -2), 64))
        moe.experts = ProjectExperts(original, "int8")
        int8.append((moe.experts.up, moe.experts.up_scale))
    del original
    model.cuda()
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    ids = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    if len(ids) <= windows[-1][1]:
        raise ValueError("WikiText is too short for the requested samples")
    corpus = torch.tensor(ids[:windows[-1][1] + 1], device="cuda")

    def select(mask):
        for index, layer in enumerate(model.model.layers):
            expert = layer.block_sparse_moe.experts
            use_int4 = index in mask
            expert.up, expert.up_scale = (int4 if use_int4 else int8)[index]
            expert.up_group = 64 if use_int4 else 0

    def score(mask, offset, chunks):
        select(mask)
        return evaluate(model, corpus[offset:offset + chunks * length + 1], chunks, length)

    baseline = [score(set(), offset, args.calibration_chunks)["nll"] for offset in args.calibration_offsets]
    sensitivity = []
    for index in range(len(int8)):
        losses = [score({index}, offset, args.calibration_chunks)["nll"] for offset in args.calibration_offsets]
        delta = [loss - ref for loss, ref in zip(losses, baseline, strict=True)]
        sensitivity.append(dict(layer=index, nll=losses, nll_delta=delta, mean_delta=sum(delta)/len(delta)))
        print("layer", index, "calibration NLL delta", delta, flush=True)

    ranked = [row["layer"] for row in sorted(sensitivity, key=lambda row: (row["mean_delta"], row["layer"]))]
    masks = {"int8": set(), "even-12": set(range(0, len(int8), 2))}
    masks.update({f"ranked-{count}": set(ranked[:count]) for count in (8, 12, 16)})
    results = {}
    for name, mask in masks.items():
        quality = score(mask, args.test_offset, args.test_chunks)
        savings = sum(bytes_used(int8[i]) - bytes_used(int4[i]) for i in mask)
        results[name] = dict(int4_layers=sorted(mask), packed_weight_savings_bytes=savings, quality=quality)
        print(name, "held-out PPL", quality["perplexity"], "weight savings MiB", savings / 2**20, flush=True)

    metadata = benchmark_provenance(args.model, args.corpus)
    metadata["corpus_token_hash"] = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = dict(environment=metadata, calibration_offsets=args.calibration_offsets,
                  calibration_chunks=args.calibration_chunks, baseline_calibration_nll=baseline,
                  test_offset=args.test_offset, test_chunks=args.test_chunks,
                  layer_sensitivity=sensitivity, rank=ranked, results=results)
    args.out.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
