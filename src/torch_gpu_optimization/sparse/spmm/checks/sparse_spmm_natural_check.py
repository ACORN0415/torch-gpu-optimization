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
    for width, dtype, index_dtype in product((7, 16, 17, 67), (torch.float16, torch.bfloat16),
                                             (torch.uint8, torch.uint16, torch.int32)):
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
    print("Natural CSR SpMM: 24 dtype, index and width combinations passed exact FP64 and changed-CSR Graph checks")


if __name__ == "__main__":
    main()
