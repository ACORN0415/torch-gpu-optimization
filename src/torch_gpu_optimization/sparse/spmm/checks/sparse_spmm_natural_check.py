"""Check unplanned CSR row grouping on CUDA, including changed graph structure."""

from itertools import product

import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_packed import natural_csr_spmm


def offsets(degrees):
    return torch.tensor((0, *degrees), dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)


def reference(bounds, columns, values, dense):
    row_ids = torch.arange(bounds.numel() - 1, device=dense.device).repeat_interleave(bounds.diff())
    terms = values.double()[:, None] * dense[columns.long()].double()
    out = dense.new_zeros((bounds.numel() - 1, dense.shape[1]), dtype=torch.float64)
    return out.index_add_(0, row_ids, terms)


@torch.inference_mode()
def main():
    widths = (1, 2, 3, 4, 6, 7, 8, 9, 16, 17, 67)
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    index_types = (torch.uint8, torch.uint16, torch.int32)
    for width, dtype, index_dtype in product(widths, dtypes, index_types):
        before = offsets((0, 0, 0, 0, 2, 3, 8, 1, 17, 0, 6))
        after = offsets((3, 2, 4, 4, 0, 0, 0, 0, 1, 18, 5))
        columns = torch.arange(37, device="cuda", dtype=torch.int32).mul(3).remainder(23).to(index_dtype)
        values = (torch.arange(37, device="cuda") % 7 - 3).to(dtype).div_(8)
        backing = torch.arange(23 * (width + 3), device="cuda").reshape(23, -1)
        dense = (backing % 11 - 5).to(dtype).div_(8)[:, 1:width + 1]
        out = torch.empty((11, width), device="cuda")
        assert natural_csr_spmm(before, columns, values, dense, out=out) is out
        torch.testing.assert_close(out.double(), reference(before, columns, values, dense), atol=0, rtol=0)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            natural_csr_spmm(before, columns, values, dense, out=out)
        before.copy_(after)
        columns.copy_(columns.flip(0))
        dense.neg_()
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out.double(), reference(after, columns, values, dense), atol=0, rtol=0)
        cast = natural_csr_spmm(after, columns, values, dense, output_dtype=dtype)
        torch.testing.assert_close(cast, out.to(dtype), atol=0, rtol=0)

    empty = torch.empty(0, device="cuda", dtype=torch.int32)
    data = torch.empty((0, 7), device="cuda")
    values = torch.empty(0, device="cuda")
    assert natural_csr_spmm(offsets(()), empty, values, data).shape == (0, 7)
    torch.testing.assert_close(natural_csr_spmm(offsets((0, 0, 0)), empty, values, data),
                               data.new_zeros((3, 7)), rtol=0, atol=0)
    try:
        natural_csr_spmm(offsets((0,)), empty, values, data, out=data.new_empty((1, 7))._neg_view())
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a lazy-negative output")
    for index, dtype in ((251, torch.uint8), (65535, torch.uint16)):
        column = torch.tensor((index,), device="cuda", dtype=torch.int32).to(dtype)
        rhs = torch.arange(index + 1, device="cuda", dtype=torch.float32)[:, None]
        val = torch.ones(1, device="cuda")
        torch.testing.assert_close(natural_csr_spmm(offsets((1,)), column, val, rhs), rhs[-1:], atol=0, rtol=0)

    # One dense row still reaches CUDA's grid-y limit at this output width.
    wide = torch.arange(2_097_121, device="cuda", dtype=torch.float32)[None, :]
    column = torch.zeros(1, device="cuda", dtype=torch.int32)
    val = torch.ones(1, device="cuda")
    torch.testing.assert_close(natural_csr_spmm(offsets((1,)), column, val, wide), wide, atol=0, rtol=0)
    count = len(widths) * len(dtypes) * len(index_types)
    print(f"Natural CSR SpMM passed {count} exact FP64 and changed-CSR Graph cases, high indices and a flattened grid")


if __name__ == "__main__":
    main()
