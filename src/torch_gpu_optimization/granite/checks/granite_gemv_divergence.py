"""Replay the two Granite generation divergences with shared prefix tokens and caches."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct
from torch_gpu_optimization.granite.benchmarks.granite_decode_bench import decode, prefill, set_phase
from torch_gpu_optimization.granite.granite_decode_gemv import project
from torch_gpu_optimization.granite.benchmarks.granite_model_bench import ProjectExperts
from torch_gpu_optimization.moe.moe_forward import prepare_route

CASES = ((4096, 106), (12288, 31))
PROMPT_LENGTH = 2048


def replay(model, experts, prompt, tokens, mode):
    set_phase(experts, mode, prefill=True)
    result = prefill(model, prompt)
    set_phase(experts, mode, prefill=False)
    cache = result.past_key_values
    for pos in range(tokens.shape[1]):
        result = decode(model, tokens[:, pos:pos + 1], cache)
    return cache


def compare_step(model, experts, token, cache):
    rows = {}
    outputs = {}
    for mode in ("int8", "gemv", "gemv-ordered"):
        set_phase(experts, mode, prefill=False)
        layers = []
        handles = [expert.register_forward_hook(
            lambda module, args, output: layers.append((args, output))) for expert in experts]
        try:
            outputs[mode] = decode(model, token, copy.deepcopy(cache)).logits[0, -1].float()
        finally:
            for handle in handles:
                handle.remove()
        rows[mode] = layers
    result = []
    for i, (expert, (args, baseline), (_, candidate)) in enumerate(zip(experts, rows["int8"], rows["gemv"])):
        expert.mode = "gemv"
        local = expert(*args)
        result.append(dict(layer=i, full_unequal=int((baseline != candidate).sum()),
                           shared_input_unequal=int((baseline != local).sum()),
                           shared_input_max_abs=(baseline.float() - local.float()).abs().max().item()))
    expert = experts[0]
    activation, ids, _ = rows["int8"][0][0]
    route = prepare_route(ids, expert.up.shape[0], kernel_sort=True)
    gate = grouped_gemm_direct(activation, expert.up, route.offsets, token_ids=route.tokens,
                               swiglu=True, weight_scales=expert.up_scale)
    down = grouped_gemm_direct(gate, expert.down, route.offsets, weight_scales=expert.down_scale)
    tree_gate = project(activation, expert.up, expert.up_scale, ids, swiglu=True)
    tree_down = project(gate[route.inverse], expert.down, expert.down_scale, ids, swiglu=False)
    first_layer = dict(gate_up_unequal=int((gate[route.inverse] != tree_gate).sum()),
                       down_unequal_with_shared_gate=int((down[route.inverse] != tree_down).sum()))
    winners = {mode: int(logits.argmax()) for mode, logits in outputs.items()}
    candidates = sorted(set(winners.values()))
    return dict(winners=winners,
                candidate_logits={mode: {i: logits[i].item() for i in candidates} for mode, logits in outputs.items()},
                top_two={mode: logits.topk(2).values.tolist() for mode, logits in outputs.items()},
                ordered_logits_equal_to_grouped=torch.equal(outputs["int8"], outputs["gemv-ordered"]),
                first_layer_projections=first_layer, layers=result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa").eval()
    experts = []
    for layer in model.model.layers:
        moe = layer.block_sparse_moe
        moe.experts = ProjectExperts(moe.experts, "int8")
        experts.append(moe.experts)
    model.cuda()
    texts = pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()
    ids = tokenizer("\n".join(t for t in texts if t), add_special_tokens=False, verbose=False)["input_ids"]
    corpus_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    ref = json.loads(args.reference.read_text())
    records = []
    for offset, step in CASES:
        prompt = torch.tensor(ids[offset:offset + PROMPT_LENGTH], device="cuda").unsqueeze(0)
        paths = {row["mode"]: row["tokens"] for row in ref
                 if row["prompt_offset"] == offset and row["prompt_tokens"] == PROMPT_LENGTH}
        assert paths["int8"][:step - 1] == paths["gemv"][:step - 1]
        assert paths["int8"][step - 1] != paths["gemv"][step - 1]
        prefix = torch.tensor(paths["int8"][:step - 1], device="cuda").unsqueeze(0)
        item = dict(offset=offset, generated_step=step,
                    recorded_winners={mode: path[step - 1] for mode, path in paths.items()}, caches={})
        for mode in ("int8", "gemv"):
            cache = replay(model, experts, prompt, prefix[:, :-1], mode)
            item["caches"][mode] = compare_step(model, experts, prefix[:, -1:], cache)
        records.append(item)
        print(offset, step, {mode: row["winners"] for mode, row in item["caches"].items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(corpus_token_hash=corpus_hash, records=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
