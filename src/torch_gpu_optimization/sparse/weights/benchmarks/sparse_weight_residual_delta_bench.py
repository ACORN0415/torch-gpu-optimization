"""Compare row-local delta columns with the existing packed FP16 residual."""

import argparse
import csv
from hashlib import sha256
import json
from functools import partial
from pathlib import Path
import random
from statistics import median
import subprocess
from time import perf_counter_ns

import torch
import triton
import triton.language as tl

from torch_gpu_optimization._paths import REPO_ROOT
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_column_codec import (
    decode_residual_columns, encode_residual_columns,
)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_row_codec import (
    decode_residual_rows, encode_residual_rows,
)
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench import int32_csr
from torch_gpu_optimization.sparse.weights.sparse_weight_residual import PreparedResidual, _fits_narrow_offsets


@triton.jit
def add_delta(offsets, chunk_offsets, descriptors, low, high, values, x, out,
              N: tl.constexpr, X0: tl.constexpr, X1: tl.constexpr, O0: tl.constexpr, O1: tl.constexpr,
              BN: tl.constexpr, NARROW: tl.constexpr, BRANCHLESS: tl.constexpr):
    row = tl.program_id(0)
    channel = tl.program_id(1) * BN + tl.arange(0, BN)
    index_dtype: tl.constexpr = tl.int32 if NARROW else tl.int64
    channel_ids = channel.to(index_dtype)
    start = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    first_chunk = tl.load(chunk_offsets + row).to(tl.int64)
    lane = tl.arange(0, 16)
    accum = tl.zeros((16, BN), tl.float32)
    for step in range(tl.cdiv(stop - start, 16)):
        entry = start + step * 16 + lane
        valid = entry < stop
        head = tl.load(descriptors + first_chunk + step).to(tl.uint32)
        low_byte = tl.load(low + entry, valid, 0).to(tl.int32)
        high_start = (head & 0x7FFFFFFF).to(tl.int64)
        wide = (head & 0x80000000) != 0
        if BRANCHLESS:
            high_byte = tl.load(high + high_start + lane, valid & wide, 0).to(tl.int32)
            col = tl.where(wide, (high_byte << 8) | low_byte, head.to(tl.int32) + low_byte)
        elif wide:
            high_byte = tl.load(high + high_start + lane, valid, 0).to(tl.int32)
            col = (high_byte << 8) | low_byte
        else:
            col = head.to(tl.int32) + low_byte
        weight = tl.load(values + entry, valid, 0).to(tl.float32)
        rhs = tl.load(x + col[:, None].to(index_dtype) * X0 + channel_ids[None, :] * X1,
                      valid[:, None] & (channel[None, :] < N), 0).to(tl.float32)
        accum += weight[:, None] * rhs
    address = out + row.to(index_dtype) * O0 + channel_ids * O1
    base = tl.load(address, channel < N, 0).to(tl.float32)
    tl.store(address, base + tl.sum(accum, axis=0), channel < N)


@triton.jit
def _accumulate(accum, x, col, weights, valid, channel, N: tl.constexpr,
                X0: tl.constexpr, X1: tl.constexpr, NARROW: tl.constexpr):
    index_type: tl.constexpr = tl.int32 if NARROW else tl.int64
    address = x + col[:, None].to(index_type) * X0 + channel[None, :].to(index_type) * X1
    rhs = tl.load(address, valid[:, None] & (channel[None, :] < N), 0).to(tl.float32)
    return accum + weights[:, None] * rhs


@triton.jit
def add_row_delta(offsets, entry_start, chunk_start, bases, low, compact_values, packed_words, x, out,
                  N: tl.constexpr, X0: tl.constexpr, X1: tl.constexpr, O0: tl.constexpr, O1: tl.constexpr,
                  BN: tl.constexpr, NARROW: tl.constexpr):
    row = tl.program_id(0)
    channel = tl.program_id(1) * BN + tl.arange(0, BN)
    degree = tl.load(offsets + row + 1) - tl.load(offsets + row)
    meta = tl.load(entry_start + row).to(tl.uint32)
    location = (meta & 0x7FFFFFFF).to(tl.int64)
    lane = tl.arange(0, 16)
    accum = tl.zeros((16, BN), tl.float32)
    if meta & 0x80000000:
        for step in range(tl.cdiv(degree, 16)):
            i = step * 16 + lane
            valid = i < degree
            word = tl.load(packed_words + location + i, valid, 0).to(tl.uint32)
            col = (word & 0xFFFF).to(tl.int32)
            weights = (word >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            accum = _accumulate(accum, x, col, weights, valid, channel, N, X0, X1, NARROW)
    else:
        first_chunk = tl.load(chunk_start + row).to(tl.int64)
        for step in range(tl.cdiv(degree, 16)):
            i = step * 16 + lane
            valid = i < degree
            base = tl.load(bases + first_chunk + step).to(tl.int32)
            col = base + tl.load(low + location + i, valid, 0).to(tl.int32)
            weights = tl.load(compact_values + location + i, valid, 0).to(tl.float32)
            accum = _accumulate(accum, x, col, weights, valid, channel, N, X0, X1, NARROW)
    index_type: tl.constexpr = tl.int32 if NARROW else tl.int64
    address = out + row.to(index_type) * O0 + channel.to(index_type) * O1
    base = tl.load(address, channel < N, 0).to(tl.float32)
    tl.store(address, base + tl.sum(accum, axis=0), channel < N)

def elapsed(start):
    return (perf_counter_ns() - start) / 1000


def prepare(rows, k, density, seed, setup_rounds, compare_rows):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    weights = torch.randn((rows, k // 4, 4), dtype=torch.float16, device=device, generator=generator)
    weights.masked_fill_(torch.rand(weights.shape, device=device, generator=generator) >= density, 0)
    selected = weights.abs().topk(2, dim=-1).indices
    structured = torch.zeros_like(weights).scatter_(-1, selected, weights.gather(-1, selected)).view(rows, k)
    packed_structured = torch.sparse.to_sparse_semi_structured(structured)
    weights = weights.view(rows, k)
    csr = int32_csr(weights - structured)
    torch.cuda.synchronize()
    packed_times, copies, encodes, uploads = [], [], [], []
    row_copies, row_encodes, row_uploads = [], [], []
    row_delta = None
    for trial in range(setup_rounds + 1):
        start = perf_counter_ns()
        packed = PreparedResidual(csr, packed=True)
        torch.cuda.synchronize()
        packed_setup = elapsed(start)
        start = perf_counter_ns()
        bounds, columns = csr.crow_indices().cpu(), csr.col_indices().cpu()
        host_copy = elapsed(start)
        start = perf_counter_ns()
        encoded = encode_residual_columns(bounds, columns)
        encode = elapsed(start)
        start = perf_counter_ns()
        delta = tuple(t.to(device) for t in encoded)
        torch.cuda.synchronize()
        upload = elapsed(start)
        if trial:
            packed_times.append(packed_setup)
            copies.append(host_copy)
            encodes.append(encode)
            uploads.append(upload)
        if compare_rows:
            start = perf_counter_ns()
            row_offsets, row_columns, row_values = (tensor.cpu() for tensor in
                                                    (csr.crow_indices(), csr.col_indices(), csr.values()))
            row_copy = elapsed(start)
            start = perf_counter_ns()
            row_encoded = encode_residual_rows(row_offsets, row_columns, row_values)
            row_encode = elapsed(start)
            start = perf_counter_ns()
            row_delta = tuple(tensor.to(device) for tensor in row_encoded)
            torch.cuda.synchronize()
            row_upload = elapsed(start)
            if trial:
                row_copies.append(row_copy)
                row_encodes.append(row_encode)
                row_uploads.append(row_upload)
    assert torch.equal(decode_residual_columns(bounds, encoded), columns)
    assert packed.nbytes == encoded.packed_nbytes
    metadata = dict(packed_setup_us=median(packed_times), delta_host_copy_us=median(copies),
                    delta_encode_us=median(encodes), delta_upload_us=median(uploads),
                    residual_nnz=columns.numel(), wide_chunks=int((encoded.descriptors < 0).sum()),
                    packed_bytes=packed.nbytes, delta_bytes=encoded.nbytes,
                    structured_bytes=packed_structured.packed.nbytes + (
                        0 if packed_structured.meta is None else packed_structured.meta.nbytes))
    if compare_rows:
        restored_columns, restored_values = decode_residual_rows(row_offsets, row_encoded)
        assert torch.equal(restored_columns, row_columns)
        assert torch.equal(restored_values.view(torch.int16), row_values.view(torch.int16))
        assert packed.nbytes == row_encoded.packed_nbytes
        metadata.update(row_delta_bytes=row_encoded.nbytes, row_host_copy_us=median(row_copies),
                        row_encode_us=median(row_encodes), row_upload_us=median(row_uploads),
                        wide_rows=int((row_encoded.entry_start < 0).sum()))
    return weights, packed_structured, csr, packed, delta, row_delta, metadata


def run_width(prepared, width, seed, samples, args, rng):
    weights, structured, csr, packed, delta, row_delta, metadata = prepared
    rows, k = weights.shape
    generator = torch.Generator(device='cuda').manual_seed(seed + width * 7)
    x = torch.randn((k, width), dtype=torch.float16, device='cuda', generator=generator).mul_(0.25)
    tolerances = dict(atol=0.125, rtol=0.002)
    reference = (weights[:16].double() @ x.double()).half()
    bn = min(32, triton.next_power_of_2(width))
    channel_tiles = triton.cdiv(width, bn)
    layout = structured @ x
    narrow = all(_fits_narrow_offsets(tensor, channel_tiles * bn) for tensor in (x, layout))
    del layout
    kernel = add_delta[(rows, channel_tiles)]

    def baseline():
        return packed._add_to_fresh_output(x, structured @ x, tile=(16, max(8, bn), 4), narrow=narrow)

    def variant(branchless):
        out = structured @ x
        kernel(csr.crow_indices(), *delta, csr.values(), x, out, width, *x.stride(), *out.stride(),
               bn, narrow, branchless, num_warps=4)
        return out

    methods = {"packed": baseline, "delta": partial(variant, False), "delta-branchless": partial(variant, True)}
    if row_delta is not None:
        row_kernel = add_row_delta[(rows, channel_tiles)]

        def row_variant():
            out = structured @ x
            row_kernel(csr.crow_indices(), *row_delta, x, out, width, *x.stride(), *out.stride(),
                       bn, narrow, num_warps=4)
            return out

        methods["row-delta"] = row_variant
    expected = baseline()
    torch.testing.assert_close(expected[:16], reference, **tolerances)
    for run in list(methods.values())[1:]:
        torch.testing.assert_close(run().view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    if args.profile:
        profile(methods[args.profile], True)
        return
    graphs = {name: capture(partial(repeat, run, args.calls)) for name,run in methods.items()}
    x.neg_()
    for graph,out in graphs.values():
        out.fill_(float('nan'))
        graph.replay()
        torch.testing.assert_close(out[:16], -reference, **tolerances)
    for name in tuple(methods)[1:]:
        torch.testing.assert_close(graphs[name][1].view(torch.int16), graphs['packed'][1].view(torch.int16), rtol=0, atol=0)
    names = list(graphs)
    times = {name:[] for name in names}
    for _ in range(args.rounds):
        rng.shuffle(names)
        for name in names:
            times[name].append(timed_replay(graphs[name][0], args.calls))
    for name in methods:
        samples.append(dict(rows=rows,k=k,width=width,seed=seed,method=name,graph_us=median(times[name]),
                            rounds_us=' '.join(f'{us:.5f}' for us in times[name]),**metadata))
    print(rows,k,width,seed,metadata['packed_bytes'],metadata['delta_bytes'],
          {n:round(median(v),3) for n,v in times.items()}, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=4096)
    parser.add_argument('--k', type=int, default=4096)
    parser.add_argument('--density', type=float, default=0.5)
    parser.add_argument('--widths', nargs='+', type=int, default=(4,8,16,32))
    parser.add_argument('--seeds', nargs='+', type=int, default=(2,7))
    parser.add_argument('--calls', type=int, default=24)
    parser.add_argument('--rounds', type=int, default=9)
    parser.add_argument('--setup-rounds', type=int, default=5)
    parser.add_argument('--out', type=Path)
    parser.add_argument("--compare-rows", action="store_true")
    parser.add_argument("--profile", choices=("packed", "delta", "delta-branchless", "row-delta"))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select timing output or profiling")
    if (min(args.rows, args.k) < 32 or args.rows % 32 or args.k % 32 or args.k > 65536
            or min(*args.widths, args.calls, args.rounds, args.setup_rounds) < 1 or not 0 < args.density < 1):
        parser.error("expected positive widths and repetitions, dimensions divisible by 32, and a density between 0 and 1")
    if args.rows >= 2**31 or any(triton.cdiv(width, 32) > 65535 for width in args.widths):
        parser.error("matrix exceeds the CUDA grid limit")
    if args.profile and (len(args.widths) != 1 or len(args.seeds) != 1):
        parser.error("profiling requires one width and seed")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rng = random.Random(29081)
    rows = []
    for seed in args.seeds:
        prepared = prepare(args.rows, args.k, args.density, seed, args.setup_rounds,
                           args.compare_rows or args.profile == "row-delta")
        for width in args.widths:
            run_width(prepared, width, seed, rows, args, rng)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        paths = (Path(__file__).resolve(), Path(__file__).resolve().with_name("sparse_weight_residual_column_codec.py"),
                 Path(__file__).resolve().with_name("sparse_weight_residual_row_codec.py"),
                 REPO_ROOT / "src/torch_gpu_optimization/sparse/weights/sparse_weight_residual.py")
        args.out.with_suffix(".json").write_text(json.dumps(dict(
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
            source_sha256={str(p.relative_to(REPO_ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths},
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
            cusparselt_backend=type(prepared[1]).__name__,
            **{key: value for key, value in vars(args).items() if key not in ("out", "profile")},
        ), indent=2) + "\n")


if __name__ == '__main__':
    main()
