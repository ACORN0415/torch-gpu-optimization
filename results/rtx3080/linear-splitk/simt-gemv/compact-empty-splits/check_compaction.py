import torch

from torch_gpu_optimization.linear.linear_gemv_split import linear_gemv_split, prepare_gemv_split
from torch_gpu_optimization.linear.linear_splitk import pack_linear_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(43)
    for dtype in (torch.float16, torch.bfloat16):
        for k in (0, 65, 259, 4099):
            a = torch.randint(-2, 3, (1, k), device="cuda").to(dtype)
            w = torch.randint(-2, 3, (7, k), device="cuda").to(dtype)
            packed = pack_linear_rows(w)
            output = a.new_empty((1, 7))
            for block in (16, 32, 64, 128, 256):
                opts = dict(splits=128, rows_per_cta=2, block_k=128,
                            fast_bulk=True, loop_stages=4, out=output)
                ref = (a.double() @ w.double().T).to(dtype)
                plain = linear_gemv_split(a, packed, **opts).clone()
                compact = linear_gemv_split(a, packed, **opts, compact_splits=True,
                                            reduction_block=block)
                assert compact is output
                torch.testing.assert_close(compact, plain, atol=0, rtol=0)
                torch.testing.assert_close(compact, ref, atol=0, rtol=0)
                run = prepare_gemv_split(a, packed, **opts, compact_splits=True,
                                         reduction_block=block)
                assert run() is output
                graph, _ = capture(run)
                a.neg_()
                output.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(output, -ref, atol=0, rtol=0)
        empty = torch.empty((0, a.shape[1]), device="cuda", dtype=dtype)
        assert prepare_gemv_split(a, empty, compact_splits=True)().shape == (1, 0)
        zeros = torch.full((1, 65), -0.0, device="cuda", dtype=dtype)
        w = torch.ones((7, 65), device="cuda", dtype=dtype)
        common = dict(splits=128, block_k=128)
        full = linear_gemv_split(zeros, w, **common)
        compact = linear_gemv_split(zeros, w, **common, compact_splits=True)
        assert torch.equal(torch.signbit(full), torch.signbit(compact))
        print(dtype, "zero sizes, one and multiple active partitions, signed zero, five widths and replay passed")
    for opts in (dict(compact_splits=1), dict(reduction_block=True), dict(reduction_block=96)):
        for method in (linear_gemv_split, prepare_gemv_split):
            try:
                method(a, packed, **opts)
            except ValueError:
                pass
            else:
                raise AssertionError(opts)
    print("Invalid compaction and block settings rejected.")


@torch.inference_mode()
def allocation_probe():
    torch.cuda.synchronize()
    for n, k, splits, block_k in ((67, 65, 128, 128), (257, 4099, 128, 256), (191, 65539, 64, 1024)):
        a, w = (torch.ones((size, k), device="cuda", dtype=torch.float16) for size in (1, n))
        output = a.new_empty((1, n))
        opts = dict(splits=splits, block_k=block_k, out=output)
        allocated = []
        for compact in (False, True):
            before = torch.cuda.memory_allocated()
            binding = prepare_gemv_split(a, w, **opts, compact_splits=compact)
            allocated.append(torch.cuda.memory_allocated() - before)
            del binding
        print(f"Incremental CUDA allocation, {n}x{k}: {allocated[0]} -> {allocated[1]} bytes")
        if k == 65:
            assert allocated[1] == 0


main()
allocation_probe()
