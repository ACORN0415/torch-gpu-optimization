"""Check adaptive panel selection and original CSR output order."""

import argparse
from contextlib import nullcontext
from itertools import product
import random
from unittest.mock import PropertyMock, patch

import torch

from torch_gpu_optimization.sparse.sddmm import sparse_sddmm_row_order
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    bind_sampled_dot_hybrid,
    make_hybrid_plan,
    sampled_dot_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_row_order import make_adaptive_sddmm_row_order


def csr(rows):
    counts = torch.tensor([len(columns) for columns in rows], dtype=torch.int32)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    cols = torch.tensor([col for row in rows for col in row], dtype=torch.int32)
    return offsets, cols


def fixture():
    rng = random.Random(1)
    empty = [[] for _ in range(64)]
    exact = [list(range(row % 4 * 16, (row % 4 + 1) * 16)) for row in range(64)]
    coarse = []
    for _ in range(64):
        groups = rng.sample(range(18), rng.randrange(2, 8))
        columns = []
        for group in groups:
            weight = rng.choice((1, 2, 4, 7))
            columns.extend(group * 8 + lane for lane in rng.sample(range(8), weight))
        coarse.append(sorted(columns))
    rows = empty + exact + coarse + [[], [143], []]
    return *csr(rows), (len(rows), 144)


def make_plan(offsets, cols, shape, order=None, *, minimum=64):
    return make_hybrid_plan(offsets, cols, shape, minimum=minimum, row_order=order, panel_columns=True,
                            tail_order="csr", compact_mapping=True, compact_tail=True,
                            tail_row_segment_size=16, tail_row_min_run=8)


def proxy(plan):
    return 256 * plan.blocks.shape[0] + 4 * plan.tail_cols.numel()


def check_planner():
    offsets, cols, shape = fixture()
    natural = torch.arange(shape[0], dtype=torch.int32)
    result = make_adaptive_sddmm_row_order(offsets, cols, shape)
    assert (result.baseline_bands, result.exact_bands, result.coarse_bands) == (2, 1, 1)
    assert result.selected_proxy < result.baseline_proxy
    torch.testing.assert_close(result.row_order[:64], natural[:64])
    torch.testing.assert_close(result.row_order[-3:], natural[-3:])
    for minimum in (1, 64, 128, 256):
        for seed in (natural, natural.flip(0)):
            selected = make_adaptive_sddmm_row_order(offsets, cols, shape, minimum=minimum, initial_order=seed)
            for ordered, original in zip(selected.row_order.split(64), seed.split(64)):
                torch.testing.assert_close(ordered.sort().values, original.sort().values)
            assert selected.selected_proxy <= selected.baseline_proxy
            assert selected.baseline_proxy == proxy(make_plan(offsets, cols, shape, seed, minimum=minimum))
            assert selected.selected_proxy == proxy(
                make_plan(offsets, cols, shape, selected.row_order, minimum=minimum),
            )
            torch.testing.assert_close(
                make_adaptive_sddmm_row_order(offsets, cols, shape, minimum=minimum, initial_order=seed).row_order,
                selected.row_order,
            )

    for count in (0, 3, 67):
        empty_shape = (count, 0)
        seed = torch.arange(count, dtype=torch.int32).flip(0)
        result = make_adaptive_sddmm_row_order(*csr([[]] * count), empty_shape, initial_order=seed)
        torch.testing.assert_close(result.row_order, seed)
        assert result.selected_proxy == result.baseline_proxy == 0
        assert result.baseline_bands == (count + 63) // 64
    for invalid in ((torch.tensor([0, 2], dtype=torch.int32), torch.tensor([0, 0], dtype=torch.int32)),
                    (torch.tensor([0, 1], dtype=torch.int32), torch.tensor([1], dtype=torch.int32))):
        try:
            make_adaptive_sddmm_row_order(*invalid, (1, 1))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid CSR accepted")
    return offsets, cols, shape


def check_pruning():
    natural = torch.arange(64, dtype=torch.int32)
    dense = [list(range(16)) for _ in range(64)]
    disjoint = [list(range(row * 16, (row + 1) * 16)) for row in range(64)]
    exact = [list(range(row % 4 * 16, (row % 4 + 1) * 16)) for row in range(64)]
    with patch.object(sparse_sddmm_row_order, "_cluster_band", wraps=sparse_sddmm_row_order._cluster_band) as cluster:
        for rows, expected in ((dense, 1024), (disjoint, 4096)):
            result = make_adaptive_sddmm_row_order(*csr(rows), (64, 1024))
            torch.testing.assert_close(result.row_order, natural)
            assert result.baseline_bands == 1 and result.baseline_proxy == result.selected_proxy == expected
        cluster.assert_not_called()
        result = make_adaptive_sddmm_row_order(*csr(exact), (64, 64))
        assert result.exact_bands == 1 and result.selected_proxy == 1024
        cluster.assert_called_once()


def features(rows, width, dtype, device, generator):
    values = torch.randint(-4, 5, (rows, width + 5), generator=generator).to(device=device, dtype=dtype) / 4
    return values[:, 2:-3]


def check_execution(offsets, cols, shape, width, dtype, device):
    selected = make_adaptive_sddmm_row_order(offsets, cols, shape)
    plan = make_plan(offsets, cols, shape, selected.row_order).to(device)
    assert plan.blocks.numel() and plan.tail_cols.numel()
    generator = torch.Generator().manual_seed(2)
    a, b = [features(rows, width, dtype, device, generator) for rows in shape]
    rows = torch.arange(shape[0]).repeat_interleave(offsets.diff())
    ref = (a.cpu()[rows].double() * b.cpu()[cols.long()].double()).sum(1).float()
    storage = torch.full((cols.numel() + 2,), 91, dtype=torch.float32, device=device)
    out = storage[1:-1]
    for config in (dict(tail_fuse_queues=True), dict(tail_fuse_queues=True, fuse_tile_tail=True)):
        config["tail_split_features"] = True
        out.fill_(float("nan"))
        assert sampled_dot_hybrid(a, b, plan, out=out, **config) is out
        torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)
        run = bind_sampled_dot_hybrid(a, b, plan, out=out, **config)
        if device == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                run()
                with torch.cuda.graph(graph, stream=stream):
                    run()
                a.neg_()
                out.fill_(float("nan"))
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
        else:
            a.neg_()
            out.fill_(float("nan"))
            run()
        torch.testing.assert_close(out.cpu(), -ref, atol=0, rtol=0)
        assert storage[0].item() == storage[-1].item() == 91
        a.neg_()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-interpreter", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    mask = check_planner()
    check_pruning()
    if args.cpu_interpreter:
        with (patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True),
              patch.object(torch.cuda, "device", side_effect=lambda _: nullcontext())):
            check_execution(*mask, 17, torch.float16, "cpu")
        print("Planner and FP16 interpreter passed natural, exact and coarse choices, CSR order and output guards")
    else:
        for dtype, width in product((torch.float16, torch.bfloat16), (17, 73, 257)):
            check_execution(*mask, width, dtype, "cuda")
        print("Six dtype/width cases passed exact CSR outputs, output guards and changed-input graph replay")


if __name__ == "__main__":
    main()
