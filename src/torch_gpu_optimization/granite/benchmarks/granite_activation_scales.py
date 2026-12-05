"""Compare weight MSE and activation-weighted MSE for partial Granite INT4."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_gpu_optimization.granite.benchmarks.granite_model_bench import ProjectExperts, evaluate
from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance
from torch_gpu_optimization.moe.moe_quantization import pack_int4_expert_weights


def collect_channel_energy(importance):
    def collect(_module, args, kwargs):
        a, ids, probabilities = args or tuple(kwargs[k] for k in ("hidden_states", "expert_ids", "probabilities"))
        weighted = a.float().square().unsqueeze(1) * probabilities.float().square().unsqueeze(2)
        importance.index_add_(0, ids.flatten().long(), weighted.flatten(0, 1))
    return collect


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa").eval()
    if model.config.model_type != "granitemoe" or model.config.hidden_act != "silu":
        raise ValueError("Expected a Granite SwiGLU MoE checkpoint")
    weights = {}
    for index, layer in enumerate(model.model.layers):
        moe = layer.block_sparse_moe
        if index % 2 == 0:
            weights[index] = moe.experts.gate_up_proj.detach().transpose(-1, -2)
        moe.experts = ProjectExperts(moe.experts, "int8")
    model.cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    ids = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    calibration_offsets = (24576, 28672)
    test_offsets = (53248, 61440)
    length, calibration_chunks, test_chunks = 128, 8, 64
    stop = max(test_offsets) + length * test_chunks + 1
    if len(ids) < stop:
        raise ValueError("WikiText does not cover the requested windows")
    corpus = torch.tensor(ids[:stop], device="cuda")
    importance = {index: torch.zeros(weight.shape[:2], device="cuda") for index, weight in weights.items()}
    handles = [
        model.model.layers[index].block_sparse_moe.experts.register_forward_pre_hook(
            collect_channel_energy(values), with_kwargs=True)
        for index, values in importance.items()
    ]
    try:
        for offset in calibration_offsets:
            for index in range(calibration_chunks):
                start = offset + index * length
                model(input_ids=corpus[start:start + length].unsqueeze(0), use_cache=False, logits_to_keep=1)
        for values in importance.values():
            if not torch.any(values > 0):
                raise RuntimeError("Calibration did not collect any expert activations")
    finally:
        for handle in handles:
            handle.remove()

    results = {}
    for name in ("int8", "absmax", "mse", "activation-weighted"):
        if name != "int8":
            for index, weight in weights.items():
                expert = model.model.layers[index].block_sparse_moe.experts
                scores = importance[index] if name == "activation-weighted" else None
                packed, scales = pack_int4_expert_weights(
                    weight.cuda(), scale_method="absmax" if name == "absmax" else "mse", importance=scores)
                expert.up, expert.up_scale, expert.up_group = packed, scales, 64
        results[name] = {
            offset: evaluate(model, corpus[offset:offset + length * test_chunks + 1], test_chunks, length)
            for offset in test_offsets
        }
        print(name, {offset: quality["perplexity"] for offset, quality in results[name].items()}, flush=True)

    metadata = benchmark_provenance(args.model, args.corpus)
    metadata.update(corpus_token_hash=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                    torch=str(torch.__version__), device=torch.cuda.get_device_name())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(
        environment=metadata, int4_layers=list(weights), calibration_offsets=calibration_offsets,
        calibration_chunks=calibration_chunks, evaluation_offsets=test_offsets, evaluation_chunks=test_chunks,
        results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
