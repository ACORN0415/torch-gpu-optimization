"""Check boundary-only cases independently of production timing fixtures."""

from itertools import product

import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_edge_grid import (
    _launch_edge_grid_spmm, edge_grid_csr_spmm, make_edge_grid_spmm_rows,
)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def check_mutating_graph_inputs():
    offsets = torch.tensor([0, 2, *([3] * 130)], dtype=torch.int32)
    plan = make_edge_grid_spmm_rows(offsets, compress_empty_rows=True).to("cuda")
    assert plan.empty_rows.ndim == 2
    gpu_offsets = offsets.cuda()
    columns = torch.tensor([0, 2, 1], device="cuda", dtype=torch.int32)
    values = torch.tensor([1.0, 5.0, 7.0], device="cuda")
    storage = torch.full((4, 8), float("nan"), device="cuda")
    dense = storage[:, 1:4]
    dense.copy_(torch.arange(12, device="cuda", dtype=torch.float32).reshape(4, 3))
    graph, output = capture(lambda: edge_grid_csr_spmm(gpu_offsets, columns, values, dense, plan, feature_tile=4))
    columns.add_(1)
    values.neg_()
    dense.mul_(0.5)
    graph.replay()
    products = values[:, None] * dense[columns.long()]
    expected = torch.zeros_like(output)
    expected[0] = products[:2].sum(0)
    expected[1] = products[2]
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    overlapping = storage.as_strided((4, 3), (2, 1))
    try:
        edge_grid_csr_spmm(gpu_offsets, columns, values, overlapping, plan)
    except ValueError as exc:
        assert "row-major dense features" in str(exc)
    else:
        raise AssertionError("Overlapping dense rows must be rejected")


@torch.inference_mode()
def main():
    cases = {
        "all-empty": [0] * 211,
        "only-long-row": [0, 983, 0],
        "edges-on-boundaries": [128, 128, 256, 0, 129, 127],
        "full-byte-range": [1] * 512,
        "noncontiguous-rows": [1, *([0] * 65537), 1, 260],
        "small-mixed": [1, 7, 0, 121, 0, 1, 7, 213, 11],
    }
    generator = torch.Generator(device="cuda").manual_seed(249)
    tests = 0
    cases_and_options = product(cases.items(), (1, 3, 4), (128, 256), (False, True), (False, True), (1, 4))
    for (label, degrees), width, block, compress, skip_split_edges, feature_tile in cases_and_options:
        counts = torch.tensor([0, *degrees], dtype=torch.int32)
        offsets = counts.cumsum(dim=0, dtype=torch.int32)
        nnz = int(offsets[-1])
        cols = (torch.arange(nnz, device="cuda", dtype=torch.int32) % 1024).contiguous()
        dense = torch.randn((1024, width), device="cuda", dtype=torch.float16, generator=generator)
        values = torch.randn((nnz,), device="cuda", dtype=torch.float16, generator=generator).mul_(0.125)
        plan = make_edge_grid_spmm_rows(offsets, block=block, compress_empty_rows=compress,
                                        skip_split_edges=skip_split_edges).to("cuda")
        expected = torch.zeros((len(degrees), width), dtype=torch.float64, device="cuda")
        degree_tensor = counts[1:].cuda()
        expected[:] = torch.segment_reduce(values.double()[:, None] * dense[cols.long()].double(),
                                           "sum", lengths=degree_tensor)
        out = torch.empty_like(expected, dtype=torch.float32)
        gpu_offsets = offsets.cuda()
        if feature_tile == 1:
            _launch_edge_grid_spmm(plan, gpu_offsets, cols, values, dense, out, ordered=False)
            torch.testing.assert_close(out.double(), expected, atol=3e-5, rtol=3e-5, msg=label)
        torch.use_deterministic_algorithms(True)
        try:
            out.fill_(float("nan"))
            edge_grid_csr_spmm(gpu_offsets, cols, values, dense, plan, out=out, feature_tile=feature_tile)
            torch.testing.assert_close(out.double(), expected, atol=3e-5, rtol=3e-5, msg=label)
            previous = out.clone()
            out.fill_(float("nan"))
            edge_grid_csr_spmm(gpu_offsets, cols, values, dense, plan, out=out, feature_tile=feature_tile)
            torch.testing.assert_close(out, previous, atol=0, rtol=0, msg=label)
        finally:
            torch.use_deterministic_algorithms(False)
        tests += 1
    print(f"{tests} compact and ordered layouts passed FP64 and deterministic repeat checks")
    check_mutating_graph_inputs()
    print("Shifted pitched input, changed-input Graph replay and overlapping-row rejection passed")


if __name__ == "__main__":
    main()
