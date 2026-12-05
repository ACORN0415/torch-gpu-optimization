"""Correctness tests. GPU: `python test_grouped_gemm.py`.
CPU logic check (no GPU): `CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 python test_grouped_gemm.py --quick`.

Reference: float32 per-expert matmul, TF32 disabled. Predeclared tolerances
(output ~unit scale): fp16 atol=rtol=1e-2, bf16 atol=6e-2 rtol=2e-2.
"""
import os
import sys

import torch

from torch_gpu_optimization.grouped.reference.grouped_gemm import (DEFAULT_CONFIG, build_tile_map, build_tile_map_cpu,  # noqa: E402
                          grouped_gemm_direct, grouped_gemm_mapped)

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
TOL = {torch.float16: dict(atol=1e-2, rtol=1e-2), torch.bfloat16: dict(atol=6e-2, rtol=2e-2)}
SENTINEL = 7.0

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def make(M, K, N, E, dtype, b_layout="nk", seed=0):
    g = torch.Generator().manual_seed(seed)
    scale = K ** -0.25
    a = (torch.randn(M, K, generator=g) * scale).to(dtype).to(DEVICE)
    if b_layout == "nk":  # [E, N, K] storage viewed as [E, K, N], like grouped_mm_probe.py
        b = (torch.randn(E, N, K, generator=g) * scale).to(dtype).to(DEVICE).transpose(-1, -2)
    else:
        b = (torch.randn(E, K, N, generator=g) * scale).to(dtype).to(DEVICE)
    return a, b


def reference(a, b, ends, out_rows):
    out = torch.full((a.shape[0], b.shape[2]), SENTINEL, dtype=torch.float32, device=a.device)
    start = 0
    for e, end in enumerate(ends):
        if end > start:
            out[start:end] = a[start:end].float() @ b[e].float()
        start = end
    return out[:out_rows]


def offsets_from_lengths(lengths):
    ends, total = [], 0
    for n in lengths:
        total += n
        ends.append(total)
    return ends


def check(name, a, b, ends, dtype, config=None):
    offs = torch.tensor(ends, dtype=torch.int32, device=DEVICE)
    covered = ends[-1]
    ref = reference(a, b, ends, a.shape[0])
    block_m = {**DEFAULT_CONFIG, **(config or {})}["BLOCK_M"]
    runs = {
        "direct": lambda o: grouped_gemm_direct(a, b, offs, out=o, config=config),
        "mapped-gpu": lambda o: grouped_gemm_mapped(a, b, offs, out=o, config=config),
        "mapped-cpu": lambda o: grouped_gemm_mapped(
            a, b, offs, tile_map=tuple(t.to(DEVICE) for t in build_tile_map_cpu(ends, a.shape[0], block_m)),
            out=o, config=config),
    }
    for variant, fn in runs.items():
        out = torch.full((a.shape[0], b.shape[2]), SENTINEL, dtype=dtype, device=DEVICE)
        fn(out)
        torch.testing.assert_close(out[:covered].float(), ref[:covered], **TOL[dtype],
                                   msg=lambda m: f"{name} {variant}: {m}")
        # rows past the last offset must be untouched
        assert bool((out[covered:] == SENTINEL).all()), f"{name} {variant}: wrote uncovered rows"
    print("ok", name)


def check_map(ends, M, block_m):
    offs = torch.tensor(ends, dtype=torch.int32, device=DEVICE)
    gpu = [t.cpu() for t in build_tile_map(offs, M, block_m)]
    cpu = build_tile_map_cpu(ends, M, block_m)
    assert torch.equal(gpu[0], cpu[0]), (ends, gpu[0], cpu[0])
    valid = cpu[0] >= 0
    assert torch.equal(gpu[1][valid], cpu[1][valid])


def cases(quick):
    yield "probe-shape", 128, 64, 64, offsets_from_lengths([16, 112])
    yield "zero-first-mid-last", 200, 40, 72, offsets_from_lengths([0, 70, 0, 0, 130, 0])
    yield "all-in-one", 97, 33, 17, offsets_from_lengths([0, 0, 97, 0])
    yield "all-empty", 50, 16, 16, [0, 0, 0]
    yield "partial-cover", 150, 48, 40, offsets_from_lengths([30, 1, 64, 20])  # 115 < 150
    yield "tile-boundaries", 256, 64, 128, offsets_from_lengths([64, 63, 1, 128])
    yield "single-rows", 9, 24, 130, offsets_from_lengths([1] * 9)
    if quick:
        return
    g = torch.Generator().manual_seed(1)
    for E in (8, 16, 64):
        for M in (E * 3 + 1, 1000, 4097):
            for skew in ("balanced", "skewed", "empty-half"):
                if skew == "balanced":
                    w = torch.ones(E)
                elif skew == "skewed":
                    w = torch.rand(E, generator=g) ** 4
                else:
                    w = torch.rand(E, generator=g) * (torch.arange(E) % 2)
                cnt = torch.multinomial(w, M, replacement=True, generator=g).bincount(minlength=E)
                yield f"E{E}-M{M}-{skew}", M, 136, 200, offsets_from_lengths(cnt.tolist())


def graph_replay():
    """Fixed shapes; offsets change between replays without recapture."""
    M, K, N, E = 512, 96, 160, 8
    dtype = torch.float16
    a, b = make(M, K, N, E, dtype, seed=3)
    offs = torch.zeros(E, dtype=torch.int32, device=DEVICE)
    routings = [offsets_from_lengths(x) for x in (
        [64] * 8, [0, 0, 512, 0, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 400], [100, 0, 0, 37, 0, 0, 200, 0])]
    for variant in ("direct", "mapped-gpu"):
        fn = (lambda: grouped_gemm_direct(a, b, offs)) if variant == "direct" else \
             (lambda: grouped_gemm_mapped(a, b, offs))
        offs.copy_(torch.tensor(routings[0], dtype=torch.int32))
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):  # compile outside capture
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn()
        for ends in routings:
            host = torch.tensor(ends, dtype=torch.int32).pin_memory()
            offs.copy_(host, non_blocking=True)
            graph.replay()
            torch.cuda.synchronize()
            ref = reference(a, b, ends, M)
            torch.testing.assert_close(out[:ends[-1]].float(), ref[:ends[-1]], **TOL[dtype])
        print("ok graph replay", variant)


def main():
    quick = "--quick" in sys.argv
    if not INTERPRET:
        print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    for name, M, K, N, ends in cases(quick):
        for block_m in (16, 64):
            check_map(ends, M, block_m)
        a, b = make(M, K, N, len(ends), torch.float16, b_layout="nk" if len(name) % 2 else "kn")
        check(name, a, b, ends, torch.float16)
    # small tiles exercise multi-tile experts in the quick interpreter run
    a, b = make(100, 50, 70, 5, torch.float16)
    small = dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=16, GROUP_M=2)
    check("small-tiles", a, b, offsets_from_lengths([0, 33, 17, 0, 41]), torch.float16, small)
    if INTERPRET:
        print("skip bf16 + graph replay: the Triton CPU interpreter mis-evaluates bf16 tl.dot")
    else:
        # BF16 tested separately (same kernel, looser tolerance)
        a, b = make(300, 72, 96, 6, torch.bfloat16)
        check("bf16", a, b, offsets_from_lengths([50, 0, 100, 3, 0, 147]), torch.bfloat16)
        graph_replay()
    print("all passed")


if __name__ == "__main__":
    main()
