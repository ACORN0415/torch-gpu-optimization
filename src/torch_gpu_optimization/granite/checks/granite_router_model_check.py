"""Compare router selections on the same hidden states from Granite decode."""

import argparse
import csv
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_gpu_optimization.granite.benchmarks.granite_dense_int8_model import HELD_OUT, Int8Projection, PackedInt8Attention, calibrate, install_int8, projections
from torch_gpu_optimization.granite.granite_direct_experts import DirectExperts, install_direct_experts
from torch_gpu_optimization.granite.granite_interlayer_decode import interlayer_logits
from torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench import STEPS, check_cache
from torch_gpu_optimization.granite.granite_rms_norm import install_decode_rms_norm
from torch_gpu_optimization.granite.granite_router import project_and_select, select_experts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--projection", action="store_true", help="Compare with separate fused-selection path")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    ids = torch.tensor(tokenizer("\n".join(t for t in texts if t), add_special_tokens=False,
                                 verbose=False)["input_ids"], device="cuda")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").eval().cuda()
    targets = projections(model)
    maxima = calibrate(model, ids, targets)
    install_int8(model, targets, maxima, "fused")
    del maxima, targets
    install_decode_rms_norm(model, fuse_residual=True)
    install_direct_experts(model)
    for module in model.modules():
        if isinstance(module, Int8Projection):
            module.fuse_single = True
        if isinstance(module, PackedInt8Attention):
            module.fuse_rope = True
        if isinstance(module, DirectExperts):
            module.fuse_gate = module.fuse_down_weight = True
    rows = []

    def probe(index):
        def hook(router, inputs, output):
            expected, probability, logits = output
            if logits.shape[0] != 1:
                return
            k = expected.shape[-1]
            if args.projection:
                expected, probability = select_experts(logits.bfloat16(), k)
                selected, weights = project_and_select(inputs[0], router.weight, k)
            else:
                selected, weights = select_experts(logits.bfloat16(), k)
            expected_sorted = expected.sort().values
            selected_sorted, order = selected.sort()
            same_set = (expected_sorted == selected_sorted).all()
            matched_prob = same_set & (probability.gather(1, expected.argsort()) == weights.gather(1, order)).all()
            ordered = logits.topk(k + 1).values
            rows.append((index, torch.stack(((expected == selected).all(),
                                            same_set,
                                            matched_prob, (ordered[:, k-1] == ordered[:, k]).all()))))
        return hook

    handles = [layer.block_sparse_moe.router.register_forward_hook(probe(index))
               for index, layer in enumerate(model.model.layers)]
    try:
        with args.out.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("offset", "step", "layer", "same_order", "same_set", "same_weights_by_sorted_id",
                             "cutoff_tie"))
            for offset in HELD_OUT:
                rows.clear()
                x = ids[offset:offset+512+STEPS].unsqueeze(0)
                check_cache(model, x, 512, "dynamic", STEPS,
                            decode=lambda m, token, cache: interlayer_logits(m, token, cache, fuse=True,
                                                                            expert_sum=True))
                layers = len(handles)
                assert len(rows) == STEPS * layers
                for i, (index, values) in enumerate(rows):
                    assert index == i % layers
                    writer.writerow((offset, i // layers + 1, index, *map(int, values.tolist())))
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
