"""Focused CUDA correctness checks for the prepared residual."""

import torch

from torch_gpu_optimization.sparse.weights.sparse_weight_residual import PreparedResidual, _fits_narrow_offsets
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench import int32_csr


def main():
    weights = torch.zeros(4, 65536, device="cuda", dtype=torch.float16)
    weights[1, 65535] = 2
    weights[2, 32768] = -3
    weights[3, 100:117] = 1
    csr = int32_csr(weights)
    for compact, packed in ((True, False), (False, False), (True, True)):
        residual = PreparedResidual(csr, compact=compact, packed=packed)
        for tile in ((16, 32, 4), (32, 32, 4), (16, 32, 2), (8, 64, 2)):
            check_tile(weights, residual, tile, narrow=False)
            check_tile(weights, residual, tile, narrow=True)
    limit = torch.iinfo(torch.int32).max
    safe = torch.empty_strided((2, 1), (limit, 1), device="meta")
    unsafe = torch.empty_strided((2, 1), (limit + 1, 1), device="meta")
    assert _fits_narrow_offsets(safe, 1)
    assert not _fits_narrow_offsets(safe, 2)
    assert not _fits_narrow_offsets(unsafe, 1)
    weights = torch.full((2, 1), 2, device="cuda", dtype=torch.float16)
    residual = PreparedResidual(int32_csr(weights))
    rhs = torch.ones(17, device="cuda", dtype=torch.float16).as_strided((1, 17), (limit + 1, 1))
    out = torch.ones(2, 17, device="cuda", dtype=torch.float16)
    residual._add_to_fresh_output(rhs, out, narrow=True)
    torch.testing.assert_close(out, torch.full_like(out, 3), atol=0, rtol=0)
    print("Passed uint16 boundary, empty rows and width, odd channel tails, strided replay and offset fallback")


def check_tile(weights, residual, tile, narrow):
    rhs = torch.ones(17, 65536, device="cuda", dtype=torch.float16).t()
    out = torch.ones(17, 4, device="cuda", dtype=rhs.dtype).t()
    assert residual._add_to_fresh_output(rhs, out, tile=tile, narrow=narrow) is out
    torch.testing.assert_close(out, 1 + weights @ rhs, atol=0, rtol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.fill_(1)
        residual._add_to_fresh_output(rhs, out, tile=tile, narrow=narrow)
    rhs.fill_(2)
    graph.replay()
    torch.testing.assert_close(out, 1 + weights @ rhs, atol=0, rtol=0)
    residual._add_to_fresh_output(rhs[:, :0], out[:, :0], tile=tile, narrow=narrow)


if __name__ == "__main__":
    main()
