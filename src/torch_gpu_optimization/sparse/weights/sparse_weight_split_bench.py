"""Compare public PyTorch SpMM paths for fixed, moderately sparse FP16 weights."""

import argparse
import csv
import statistics

import torch

from torch_gpu_optimization.sparse.weights.sparse_weight_residual import PreparedResidual


def make_weights(size, layout, generator):
    groups = torch.randn(size, size // 4, 4, device="cuda",
                         dtype=torch.float16, generator=generator)
    ranks = torch.rand(groups.shape, device="cuda", generator=generator).argsort(dim=-1)
    if layout == "random":
        keep = torch.rand(groups.shape, device="cuda", generator=generator) < 0.5
    else:
        keep = ranks < 2
    weights = groups.masked_fill(~keep, 0)
    selected = weights.abs().topk(2, dim=-1).indices
    structured = torch.zeros_like(weights).scatter_(-1, selected, weights.gather(-1, selected))
    return weights.view(size, size), structured.view(size, size)


def int32_csr(weights):
    csr = weights.to_sparse_csr()
    return torch.sparse_csr_tensor(csr.crow_indices().int(), csr.col_indices().int(),
                                   csr.values(), size=csr.shape, check_invariants=True)


def csr_bytes(matrix):
    return sum(t.nbytes for t in (matrix.values(), matrix.crow_indices(), matrix.col_indices()))


def time_graph(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    for _ in range(20):
        graph.replay()
    samples = []
    for _ in range(9):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 10)
    del output
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--size", type=int, choices=(1024, 4096), required=True)
    parser.add_argument("--profile", choices=("dense", "csr", "split", "structured", "split-i32", "split-u16"))
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.profile and args.out:
        parser.error("--out is only supported for timing sweeps")
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rows = []
    layouts = ("random", "2:4") if not args.profile else (
        "2:4" if args.profile == "structured" else "random",
    )
    for layout in layouts:
        w, structured = make_weights(args.size, layout, generator)
        packed = torch.sparse.to_sparse_semi_structured(structured)
        packed_bytes = packed.packed.nbytes
        if packed.meta is not None:
            packed_bytes += packed.meta.nbytes
        csr = int32_csr(w)
        remainder = w - structured
        torch.testing.assert_close(structured + remainder, w, atol=0, rtol=0)
        assert not (structured.ne(0) & remainder.ne(0)).any().item()
        residual = int32_csr(remainder) if layout == "random" else None
        del remainder
        if residual is not None:
            residual_i32 = PreparedResidual(residual, compact=False)
            residual_u16 = PreparedResidual(residual)
        for rhs in ((8, 32, 128) if not args.profile else (32,)):
            x = torch.randn(args.size, rhs, device="cuda", dtype=w.dtype, generator=generator)
            methods = {
                "dense": (lambda: w @ x, w.nbytes),
                "csr": (lambda: csr @ x, csr_bytes(csr)),
            }
            if residual is None:
                methods["structured"] = (lambda: packed @ x, packed_bytes)
            else:
                methods["split"] = (lambda: (packed @ x) + (residual @ x),
                                    packed_bytes + csr_bytes(residual))
                methods["split-i32"] = (lambda: residual_i32._add_to_fresh_output(x, packed @ x),
                                        packed_bytes + residual_i32.nbytes)
                methods["split-u16"] = (lambda: residual_u16._add_to_fresh_output(x, packed @ x),
                                        packed_bytes + residual_u16.nbytes)
            if residual is not None and not args.profile:
                torch.testing.assert_close(methods["split-i32"][0](), methods["split-u16"][0](),
                                           atol=0, rtol=0)
            if args.seed % 2 == 0:
                methods = dict(reversed(list(methods.items())))
            reference = (w.double() @ x.double()).half()
            for name, (fn, weight_bytes) in methods.items():
                if args.profile and name != args.profile:
                    continue
                output = fn()
                atol = 1.0 if name == "csr" else 0.125
                torch.testing.assert_close(output, reference, atol=atol, rtol=0.002, msg=lambda msg: f"{name}: {msg}")
                delta = output.float() - reference.float()
                error = delta.abs().max().item()
                relative_l2 = (delta.norm() / reference.float().norm()).item()
                if relative_l2 > (0.005 if name == "csr" else 0.001):
                    raise AssertionError(f"{name}: relative L2 error {relative_l2:g}")
                del delta
                del output
                if args.profile:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    try:
                        for _ in range(32):
                            fn()
                        torch.cuda.synchronize()
                    finally:
                        torch.cuda.cudart().cudaProfilerStop()
                    continue
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                output = fn()
                peak = torch.cuda.max_memory_allocated() - base
                del output
                rows.append(dict(seed=args.seed, size=args.size, layout=layout, rhs=rhs,
                                 method=name, structured_backend=type(packed).__name__,
                                 torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
                                 csr_index_bits=csr.col_indices().element_size() * 8, nnz=csr._nnz(),
                                 residual_nnz=residual._nnz() if residual is not None else 0,
                                 weight_bytes=weight_bytes, peak_extra_bytes=peak,
                                 max_abs_error=error, relative_l2=relative_l2,
                                 graph_us=time_graph(fn)))
    if args.out:
        with open(args.out, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
