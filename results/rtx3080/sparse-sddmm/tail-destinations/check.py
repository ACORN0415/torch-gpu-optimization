"""Check compact tail destinations and the original CSR output order."""

import argparse
from contextlib import nullcontext
from itertools import product
from unittest.mock import PropertyMock, patch

import numpy as np
import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    _compact_segment_destinations, _compact_tail_destinations, bind_sampled_dot_hybrid, make_hybrid_plan,
    make_row_pairs, sampled_dot_hybrid,
)


def fixture():
    generator = torch.Generator().manual_seed(53)
    shape = (37, 353)
    degrees = (1, 3, 8, 11, 20, 33, 64)
    parts = []
    for row in range(shape[0]):
        cols = (torch.randperm(shape[1] - 32, generator=generator)[:degrees[row % len(degrees)]] + 32).sort().values
        prefix = torch.arange(15 if row < 16 else 0)
        parts.append(torch.cat((prefix, cols)).int())
    counts = torch.tensor([len(part) for part in parts], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    return offsets, torch.cat(parts), shape


def check_encoded(raw, compact):
    bases = compact.tail_destination_bases
    assert bases is not None and compact.destinations.dtype == torch.uint16
    assert compact.nbytes < raw.nbytes
    flat = compact.tail_rows.numel()
    index = torch.arange(compact.destinations.numel())
    if compact.tail_segment_destinations is None:
        group = torch.where(index < flat, index >> 5, ((flat + 31) >> 5) + ((index - flat) >> 5))
        restored = bases[group].long() + compact.destinations.long()
    else:
        assert compact.tail_segment_destinations.dtype == torch.uint8
        assert compact.tail_segments.shape[1] == 3
        flat_values = bases[index >> 5].long() + compact.destinations.long()
        segments = compact.tail_segments
        segment_bases = segments[:-1, 2].repeat_interleave(segments[:, 1].diff())
        segment_values = segment_bases.long() + compact.tail_segment_destinations.long()
        restored = torch.cat((flat_values, segment_values))
    torch.testing.assert_close(restored, raw.destinations.long(), atol=0, rtol=0)


def check_planner():
    empty = make_hybrid_plan(torch.zeros(2, dtype=torch.int32), torch.empty(0, dtype=torch.int32), (1, 1))
    for flat in (0, 31, 32, 33, 65):
        # A queue boundary can jump backwards by more than uint16. Reverse
        # some positions inside each queue to catch subtraction from the
        # first value instead of the minimum.
        flat_dest = 100_000 + np.arange(flat, dtype=np.int32)[::-1]
        segment_dest = np.arange(19, dtype=np.int32)[::-1].copy()
        segment_dest[0] = 0
        segment_dest[-1] = 65_535
        raw = empty._replace(tail_rows=torch.zeros(flat, dtype=torch.int32),
                             destinations=torch.from_numpy(np.r_[flat_dest, segment_dest]))
        assert len(raw.destinations) >= 19
        compact = _compact_tail_destinations(raw)
        check_encoded(raw, compact)
        assert int(compact.destinations.int().max()) == 65_535
        overflow = raw._replace(destinations=raw.destinations.clone())
        overflow.destinations[-1] = 65_536
        assert _compact_tail_destinations(overflow) is overflow
    tiny = empty._replace(destinations=torch.tensor([0, 1], dtype=torch.int32))
    assert _compact_tail_destinations(tiny) is tiny
    assert _compact_tail_destinations(empty) is empty

    for flat in (0, 31, 32, 33):
        flat_dest = 100_000 + np.arange(flat, dtype=np.int32)[::-1]
        segment_dest = np.r_[np.arange(17, dtype=np.int32), 50_000 + np.arange(13, dtype=np.int32)]
        segment_dest[16] = 255
        raw = empty._replace(tail_rows=torch.zeros(flat, dtype=torch.int32),
                             destinations=torch.from_numpy(np.r_[flat_dest, segment_dest]),
                             tail_segments=torch.tensor([[2, flat], [4, flat + 17], [-1, flat + 30]], dtype=torch.int32))
        compact = _compact_segment_destinations(raw)
        check_encoded(raw, compact)
        assert int(compact.tail_segment_destinations.int().max()) == 255
        overflow = raw._replace(destinations=raw.destinations.clone())
        overflow.destinations[flat + 16] = 256
        assert _compact_segment_destinations(overflow) is None
        check_encoded(overflow, _compact_tail_destinations(overflow))

    # Three-edge segments fit U8 and save bytes against int32, but their
    # descriptor overhead exceeds the fixed groups. Keep this case measurable.
    short = empty._replace(destinations=torch.arange(24, dtype=torch.int32),
                           tail_segments=torch.stack((torch.arange(9, dtype=torch.int32),
                                                      torch.arange(0, 25, 3, dtype=torch.int32)), dim=1))
    compact = _compact_segment_destinations(short)
    check_encoded(short, compact)
    assert _compact_tail_destinations(short).nbytes < compact.nbytes < short.nbytes


def features(shape, width, dtype, device):
    cpu = [(((torch.arange(rows * width) % scale) - 5) / 16).reshape(rows, width).to(dtype)
           for rows, scale in zip(shape, (11, 13))]
    pitched = [torch.full((rows, width + pad), float("nan"), device=device, dtype=dtype)
               [:, 1:width + 1].copy_(tensor.to(device))
               for rows, tensor, pad in zip(shape, cpu, (7, 15))]
    return cpu, pitched


def check_execution(dtype, width, case, device, segment_destinations=False):
    offsets, cols, shape = fixture()
    rows = torch.arange(shape[0]).repeat_interleave(offsets.diff())
    opts = dict(minimum=256 if case == "identity" else 64, tail_order="csr",
                compact_tail=True, compact_mapping=True, panel_columns=case == "packed",
                tail_row_segment_size=0 if case == "flat" else 16,
                tail_row_min_run=8 if case in ("packed", "identity") else 0)
    original = make_hybrid_plan(offsets, cols, shape, **opts)
    candidate = make_hybrid_plan(offsets, cols, shape, compact_destinations=not segment_destinations,
                                 compact_segment_destinations=segment_destinations, **opts)
    if case == "identity":
        assert not original.destinations.numel() and original.tail_flat_edges is not None
        assert candidate.tail_destination_bases is None and candidate.destinations.dtype == torch.int32
    else:
        check_encoded(original, candidate)
    assert (candidate.tail_segment_destinations is not None) == (segment_destinations and case in ("segment", "packed"))
    if case == "packed":
        assert candidate.tail_segments is not None and candidate.tail_rows.numel() and candidate.blocks.numel()
    elif case == "segment":
        assert candidate.tail_segments is not None and not candidate.tail_rows.numel()
    elif case == "flat":
        assert candidate.tail_segments is None

    grouping = (dict(pairs=make_row_pairs(candidate).to(device)) if case == "flat" else {})
    a_cpu, tensors = features(shape, width, dtype, device)
    a, b = tensors
    ref = (a_cpu[0][rows].double() * a_cpu[1][cols.long()].double()).sum(1).float()
    original, candidate = (p.to(device) for p in (original, candidate))
    storage = torch.full((cols.numel() + 2,), 91, dtype=torch.float32, device=device)
    out = storage[1:-1]
    if case != "identity":
        bad_plan = original._replace(destinations=original.destinations[:0])
        try:
            sampled_dot_hybrid(a, b, bad_plan, out=out, **grouping)
        except ValueError:
            pass
        else:
            raise AssertionError("Mixed plan without CSR scatter destinations was accepted")
    configurations = (
        dict(tail_num_warps=2, tail_segment_num_warps=1, tail_segment_edges_per_program=4),
        dict(tail_fuse_queues=True, tail_num_warps=2),
        dict(fuse_tile_tail=True, tail_fuse_queues=True),
    )
    for launches in configurations:
        config = dict(tail_split_features=True, **launches, **grouping)
        expected = sampled_dot_hybrid(a, b, original, **config)
        actual = sampled_dot_hybrid(a, b, candidate, **config)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(actual.cpu(), ref, atol=0, rtol=0)
        out.fill_(float("nan"))
        assert sampled_dot_hybrid(a, b, candidate, out=out, **config) is out
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        run = bind_sampled_dot_hybrid(a, b, candidate, out=out, **config)
        if candidate.tail_segment_destinations is not None or candidate.tail_destination_bases is not None:
            if candidate.tail_segment_destinations is not None:
                bad_plan = candidate._replace(tail_segment_destinations=candidate.tail_segment_destinations[:-1])
            else:
                bad_plan = candidate._replace(tail_destination_bases=candidate.tail_destination_bases[:-1])
            try:
                bind_sampled_dot_hybrid(a, b, bad_plan, out=out, **config)
            except ValueError:
                pass
            else:
                raise AssertionError("Malformed compact group base vector was accepted")

        if device == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                run()
                with torch.cuda.graph(graph, stream=stream):
                    run()
                b.neg_()
                out.fill_(float("nan"))
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
        else:
            b.neg_()
            out.fill_(float("nan"))
            run()
        torch.testing.assert_close(out.cpu(), -ref, atol=0, rtol=0)
        assert storage[0].item() == storage[-1].item() == 91
        b.neg_()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-interpreter", action="store_true")
    parser.add_argument("--segment-destinations", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_planner()
    if args.cpu_interpreter:
        with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True),              patch.object(torch.cuda, "device", side_effect=lambda _: nullcontext()):
            for case in ("flat", "segment", "packed", "identity"):
                check_execution(torch.float16, 17, case, "cpu", args.segment_destinations)
            check_execution(torch.bfloat16, 73, "identity", "cpu", args.segment_destinations)
        print("CPU interpreter checks passed for compact modes, overflow fallback, FP64 and output guards")
    else:
        for dtype, width, case in product((torch.float16, torch.bfloat16), (17, 73, 257),
                                          ("flat", "segment", "packed", "identity")):
            check_execution(dtype, width, case, "cuda", args.segment_destinations)
        print("24 GPU case/dtype/width inputs passed exact FP64, three launch modes, and changed-input graph replay")


if __name__ == "__main__":
    main()
