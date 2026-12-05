"""Check Granite separate and fused QKV with identical cached-decode input tokens."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from torch_gpu_optimization.granite.benchmarks.granite_dense_int8_model import calibrate, install_int8, projections


def run(path, tokens, layout):
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").eval().cuda()
    targets = projections(model)
    peaks = calibrate(model, tokens["calibration"], targets)
    install_int8(model, targets, peaks, layout)
    del targets, peaks
    values = {}
    for length in (16, 128):
        ids = tokens["evaluation"][:length].unsqueeze(0)
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        captured = [out.logits.cpu()]
        for step in range(2):
            token = tokens["evaluation"][length + step:length + step + 1].unsqueeze(0)
            out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
            captured.append(out.logits.cpu())
        for cache in out.past_key_values.layers:
            captured.extend((cache.keys.cpu().contiguous(), cache.values.cpu().contiguous()))
        values[length] = captured
    return values


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    rng = torch.Generator().manual_seed(24)
    tokens = {name: torch.randint(0, 49155, (length,), generator=rng).cuda()
              for name, length in (("calibration", 4608), ("evaluation", 130))}
    separate = run(args.model, tokens, "separate")
    torch.cuda.empty_cache()
    packed = run(args.model, tokens, "fused")
    for length in separate:
        ref, actual = separate[length], packed[length]
        assert len(ref) == len(actual)
        logits = [float((a.float() - b.float()).abs().max()) for a, b in zip(ref[:3], actual[:3])]
        cache = max(float((a.float() - b.float()).abs().max()) for a, b in zip(ref[3:], actual[3:]))
        print(json.dumps(dict(prefill=length, max_abs_logit_deltas=logits, max_abs_cache_delta=cache)),
              flush=True)
        for a, b in zip(ref, actual):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


if __name__ == "__main__":
    main()
