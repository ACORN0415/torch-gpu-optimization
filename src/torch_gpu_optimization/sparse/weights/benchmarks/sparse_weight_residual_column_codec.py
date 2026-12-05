"""Encode unsigned 16-bit CSR columns in row-local chunks for FP16 residual SpMM."""

import argparse
from statistics import median
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np
import torch


CHUNK_SIZE = 16
_WIDE_FLAG = np.uint32(1 << 31)
_WIDE_OFFSET_MASK = np.uint32((1 << 31) - 1)


class ResidualColumns(NamedTuple):
    """Packed metadata, with one descriptor per row-local group of 16 entries."""

    chunk_offsets: torch.Tensor
    descriptors: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor

    @property
    def packed_nbytes(self):
        """Resident bytes for int32 row offsets and packed FP16/u16 entries."""
        return 4 * self.chunk_offsets.numel() + 4 * self.low.numel()

    @property
    def nbytes(self):
        """Resident bytes including the existing CSR offsets and FP16 weights."""
        csr_offsets = 4 * self.chunk_offsets.numel()
        weights = 2 * self.low.numel()
        metadata = sum(tensor.nbytes for tensor in self)
        return csr_offsets + weights + metadata

    @property
    def savings_bytes(self):
        return self.packed_nbytes - self.nbytes


def _cpu_vector(tensor, dtype, label):
    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
            or tensor.layout != torch.strided or tensor.ndim != 1 or tensor.dtype != dtype):
        raise ValueError(f"Expected {label} as a one-dimensional CPU {dtype} tensor")
    return tensor.resolve_neg().numpy()


def _row_bounds(offsets, entries):
    bounds = _cpu_vector(offsets, torch.int32, "CSR offsets")
    if (not len(bounds) or entries > np.iinfo(np.int32).max or bounds[0] != 0
            or bounds[-1] != entries or np.any(bounds[1:] < bounds[:-1])):
        raise ValueError("Expected CSR offsets from zero to the int32-sized entry count")
    return bounds


def _chunk_layout(bounds):
    row_lengths = np.diff(bounds).astype(np.int64)
    row_counts = (row_lengths + CHUNK_SIZE - 1) // CHUNK_SIZE
    chunk_offsets = np.empty(len(bounds), dtype=np.int32)
    chunk_offsets[0] = 0
    np.cumsum(row_counts, dtype=np.int32, out=chunk_offsets[1:])

    rows = np.repeat(np.arange(len(row_counts), dtype=np.int32), row_counts)
    positions = np.arange(len(rows), dtype=np.int32) - chunk_offsets[rows]
    starts = bounds[rows] + CHUNK_SIZE * positions
    lengths = np.minimum(CHUNK_SIZE, bounds[rows + 1] - starts)
    return chunk_offsets, starts, lengths


def encode_residual_columns(offsets, columns):
    """Return an exact encoding without reordering or deduplicating columns.

    A regular int32 descriptor holds a base column. Its uint8 entries are
    relative offsets from that base. A descriptor with bit 31 set uses
    bits 0–30 as a byte index in the high array. Those entries are stored as
    absolute unsigned 16-bit columns split across the low and high arrays.
    Wide chunks store high bytes for live entries only. Empty rows have no
    descriptors, and chunks never cross a row boundary.

    The encoding is returned even if it is larger than packed uint32 entries.
    Use savings_bytes to select a representation before storing it on device.
    """
    indices = _cpu_vector(columns, torch.int32, "CSR columns")
    bounds = _row_bounds(offsets, len(indices))
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) > 65535):
        raise ValueError("Expected unsigned 16-bit column IDs")

    chunk_offsets, starts, lengths = _chunk_layout(bounds)
    minima = np.minimum.reduceat(indices, starts)
    maxima = np.maximum.reduceat(indices, starts)
    wide = maxima - minima > 255
    wide_lengths = lengths * wide
    high_starts = (wide_lengths.cumsum(dtype=np.int32) - wide_lengths).astype(np.uint32)
    descriptors = np.where(wide, high_starts | _WIDE_FLAG, minima.astype(np.uint32)).view(np.int32)

    entry_bases = np.repeat(np.where(wide, 0, minima), lengths)
    low = (indices - entry_bases).astype(np.uint8)
    high = ((indices[np.repeat(wide, lengths)] >> 8).astype(np.uint8)
            if wide.any() else np.empty(0, dtype=np.uint8))
    return ResidualColumns(*(torch.from_numpy(tensor) for tensor in (chunk_offsets, descriptors, low, high)))


def decode_residual_columns(offsets, encoded):
    """Recover the original CPU int32 column vector using the original row offsets."""
    stored_offsets = _cpu_vector(encoded.chunk_offsets, torch.int32, "chunk offsets")
    descriptors = _cpu_vector(encoded.descriptors, torch.int32, "chunk descriptors").view(np.uint32)
    low = _cpu_vector(encoded.low, torch.uint8, "low bytes")
    high = _cpu_vector(encoded.high, torch.uint8, "high bytes")
    bounds = _row_bounds(offsets, len(low))
    chunk_offsets, _, lengths = _chunk_layout(bounds)
    if len(descriptors) != len(lengths) or not np.array_equal(stored_offsets, chunk_offsets):
        raise ValueError("Expected matching row-local chunk descriptors")

    wide = (descriptors & _WIDE_FLAG) != 0
    payloads = descriptors & _WIDE_OFFSET_MASK
    wide_lengths = lengths[wide]
    expected = wide_lengths.cumsum(dtype=np.int32) - wide_lengths
    if (int(wide_lengths.sum(dtype=np.int64)) != len(high)
            or not np.array_equal(payloads[wide], expected)
            or np.any(payloads[~wide] > 65535)):
        raise ValueError("Invalid column chunk range or fallback byte offset")

    bases = np.where(wide, 0, payloads).astype(np.int32)
    columns = low.astype(np.int32) + np.repeat(bases, lengths)
    if wide.any():
        columns[np.repeat(wide, lengths)] |= high.astype(np.int32) << 8
    if len(columns) and int(columns.max()) > 65535:
        raise ValueError("Decoded column exceeds the unsigned 16-bit range")
    return torch.from_numpy(columns)


def _csr(rows):
    lengths = np.asarray([len(row) for row in rows], dtype=np.int32)
    offsets = np.r_[np.int32(0), lengths.cumsum(dtype=np.int32)]
    columns = np.array([col for row in rows for col in row], dtype=np.int32)
    return torch.from_numpy(offsets), torch.from_numpy(columns)


def check_codec():
    # Each case names the intended decoded bits, row ownership and fallback size.
    cases = (
        ("empty matrix", [], (0,), 0, 0),
        ("empty rows", [[], [], []], (0, 0, 0, 0), 0, 0),
        ("compact and unsorted duplicates", [[255, 0, 255, 1], [], [5, 2, 2]],
         (0, 1, 1, 2), 0, 0),
        ("dense rows with tails", [list(range(16)), list(range(17)), [], list(range(32))],
         (0, 1, 3, 3, 5), 0, 0),
        ("wide final chunks", [[0, 256, 3], [], [100] * 16 + [1, 257]],
         (0, 1, 1, 3), 2, 5),
        ("high columns", [[65535, 65280, 65535], [65535, 65279, 0], [512]],
         (0, 1, 2, 3), 1, 3),
    )
    for label, rows, chunks, wide_count, high_bytes in cases:
        offsets, columns = _csr(rows)
        encoded = encode_residual_columns(offsets, columns)
        torch.testing.assert_close(decode_residual_columns(offsets, encoded), columns)
        assert tuple(encoded.chunk_offsets.tolist()) == chunks, label
        assert int((encoded.descriptors < 0).sum()) == wide_count, label
        assert encoded.high.numel() == high_bytes, label
        entries, row_ptrs, count = columns.numel(), offsets.numel(), chunks[-1]
        assert encoded.nbytes == 3 * entries + high_bytes + 4 * count + 8 * row_ptrs, label
        assert encoded.packed_nbytes == 4 * entries + 4 * row_ptrs, label
        assert encoded.savings_bytes == entries - high_bytes - 4 * count - 4 * row_ptrs, label
        if wide_count:
            assert encoded.descriptors[encoded.descriptors < 0][0].item() == -(1 << 31), label

    offsets, columns = _csr([[1, 2, 2], [0, 65535]])
    # Non-contiguous CPU views are valid. Exact round trip must not rely on array strides.
    padded = torch.empty(columns.numel() * 2, dtype=torch.int32)
    padded[::2] = columns
    torch.testing.assert_close(decode_residual_columns(offsets, encode_residual_columns(offsets, padded[::2])), columns)
    for bad_offsets, bad_columns in ((torch.tensor([0, 5, 2, 5], dtype=torch.int32), columns),
                                     (offsets, torch.full_like(columns, 65536)),
                                     (offsets, columns.long())):
        try:
            encode_residual_columns(bad_offsets, bad_columns)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid CSR indexes accepted")
    print("CPU codec checks passed for empty, compact, dense, wide, high-index and ragged CSR rows.")


def _synthetic_residual(rows, columns, seed):
    """Sample 50% support and remove each 4-entry group's two largest magnitudes."""
    rng = np.random.default_rng(seed)
    counts = np.empty(rows, dtype=np.int32)
    indices = []
    for row in range(rows):
        present = rng.random((columns // 4, 4)) < 0.5
        magnitude = np.where(present, rng.random(present.shape), -1.0)
        selected = magnitude.argsort(axis=-1)[:, -2:]
        np.put_along_axis(present, selected, False, axis=-1)
        entries = np.flatnonzero(present).astype(np.int32)
        indices.append(entries)
        counts[row] = len(entries)
    offsets = np.r_[np.int32(0), counts.cumsum(dtype=np.int32)]
    return torch.from_numpy(offsets), torch.from_numpy(np.concatenate(indices))


def measure(size, seed, repeats):
    offsets, columns = _synthetic_residual(size, size, seed)
    first = encode_residual_columns(offsets, columns)
    torch.testing.assert_close(decode_residual_columns(offsets, first), columns, atol=0, rtol=0)
    encode_ms, decode_ms = [], []
    for _ in range(repeats):
        started = perf_counter_ns()
        encoded = encode_residual_columns(offsets, columns)
        encode_ms.append((perf_counter_ns() - started) / 1e6)
        started = perf_counter_ns()
        recovered = decode_residual_columns(offsets, encoded)
        decode_ms.append((perf_counter_ns() - started) / 1e6)
        assert torch.equal(columns, recovered)
    wide = int((first.descriptors < 0).sum())
    reduction = 100 * first.savings_bytes / first.packed_nbytes
    print(f"{size}x{size} 50% support seed={seed} entries={columns.numel()} chunks={first.descriptors.numel()} "
          f"wide_chunks={wide} wide_bytes={first.high.numel()} packed_bytes={first.packed_nbytes} "
          f"encoded_bytes={first.nbytes} reduction={reduction:.2f}% "
          f"encode_median_ms={median(encode_ms):.3f} decode_median_ms={median(decode_ms):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Also time 1024 and 4096-square synthetic inputs")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=8726)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.set_num_threads(1)
    check_codec()
    if args.benchmark:
        for size in (1024, 4096):
            measure(size, args.seed, args.repeats)


if __name__ == "__main__":
    main()
