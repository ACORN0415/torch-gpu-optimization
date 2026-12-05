"""Encode exact FP16 CSR residuals using one compact-or-wide decision per row."""

import argparse
from statistics import median
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np
import torch

from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_column_codec import (
    CHUNK_SIZE,
    _WIDE_FLAG,
    _chunk_layout,
    _cpu_vector,
    _csr,
    _row_bounds,
    encode_residual_columns,
)


class ResidualRows(NamedTuple):
    """Metadata and value streams needed after preparation."""

    entry_start: torch.Tensor
    chunk_start: torch.Tensor
    bases: torch.Tensor
    low: torch.Tensor
    compact_values: torch.Tensor
    wide_words: torch.Tensor

    @property
    def packed_nbytes(self):
        """Resident bytes for the original int32 row offsets and packed entries."""
        entries = self.compact_values.numel() + self.wide_words.numel()
        return 4 * (self.entry_start.numel() + 1) + 4 * entries

    @property
    def nbytes(self):
        """Resident bytes including the original int32 CSR row offsets."""
        return 4 * (self.entry_start.numel() + 1) + sum(tensor.nbytes for tensor in self)

    @property
    def savings_bytes(self):
        return self.packed_nbytes - self.nbytes


def _exclusive_sum(counts):
    return counts.cumsum(dtype=np.int32) - counts


def _row_streams(degrees, chunk_counts, wide):
    compact_entries = np.where(wide, 0, degrees)
    wide_entries = np.where(wide, degrees, 0)
    compact_start = _exclusive_sum(compact_entries).astype(np.uint32)
    wide_start = _exclusive_sum(wide_entries).astype(np.uint32)
    entry_start = np.where(wide, wide_start | _WIDE_FLAG, compact_start).view(np.int32)
    chunk_start = _exclusive_sum(np.where(wide, 0, chunk_counts))
    return entry_start, chunk_start


def encode_residual_rows(offsets, columns, values):
    """Pack CPU FP16 CSR without changing its entry order or value bits.

    A row is compact if every one of its 16-entry chunks fits offsets of
    0–255 from that chunk's minimum column. Compact rows contribute uint16
    bases, uint8 offsets and FP16 values to the corresponding streams. A
    single wide chunk routes the entire row to the usual uint32 word stream,
    with the unsigned column in the low half and FP16 bits in the high half.

    entry_start has a sign bit for wide rows and a 31-bit element index into
    the matching value stream. chunk_start indexes bases for compact rows.
    The original CSR row offsets give the degree; empty rows are compact
    and consume no entries or bases.
    """
    indices = _cpu_vector(columns, torch.int32, "CSR columns")
    bits = _cpu_vector(values, torch.float16, "CSR values").view(np.uint16)
    bounds = _row_bounds(offsets, len(indices))
    if len(bits) != len(indices):
        raise ValueError("Expected the same number of CSR columns and values")
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) > 65535):
        raise ValueError("Expected unsigned 16-bit column IDs")

    chunk_offsets, starts, lengths = _chunk_layout(bounds)
    minima = np.minimum.reduceat(indices, starts)
    maxima = np.maximum.reduceat(indices, starts)
    degrees = np.diff(bounds)
    chunk_counts = np.diff(chunk_offsets)
    nonempty = degrees > 0
    wide = np.zeros(len(degrees), dtype=bool)
    wide[nonempty] = np.logical_or.reduceat(maxima - minima > 255, chunk_offsets[:-1][nonempty])
    entry_start, chunk_start = _row_streams(degrees, chunk_counts, wide)

    compact_chunks = np.repeat(~wide, chunk_counts)
    wide_entries = np.repeat(wide, degrees)
    compact_bases = minima[compact_chunks]
    entry_bases = np.repeat(compact_bases, lengths[compact_chunks])
    low = (indices[~wide_entries] - entry_bases).astype(np.uint8)
    compact_values = bits[~wide_entries].view(np.float16)
    wide_words = ((bits[wide_entries].astype(np.uint32) << 16)
                  | indices[wide_entries].astype(np.uint32))
    arrays = (entry_start, chunk_start, compact_bases.astype(np.uint16), low, compact_values, wide_words)
    return ResidualRows(*(torch.from_numpy(array) for array in arrays))


def decode_residual_rows(offsets, encoded):
    """Reconstruct the original int32 columns and bitwise-identical FP16 values."""
    entry_start = _cpu_vector(encoded.entry_start, torch.int32, "entry starts")
    chunk_start = _cpu_vector(encoded.chunk_start, torch.int32, "chunk starts")
    bases = _cpu_vector(encoded.bases, torch.uint16, "compact bases")
    low = _cpu_vector(encoded.low, torch.uint8, "compact offsets")
    compact_bits = _cpu_vector(encoded.compact_values, torch.float16, "compact values").view(np.uint16)
    wide_words = _cpu_vector(encoded.wide_words, torch.uint32, "wide words")
    bounds = _row_bounds(offsets, len(low) + len(wide_words))
    degrees = np.diff(bounds)
    chunk_offsets, _, lengths = _chunk_layout(bounds)
    chunk_counts = np.diff(chunk_offsets)
    if len(entry_start) != len(degrees) or len(chunk_start) != len(degrees):
        raise ValueError("Expected one entry and chunk start for every CSR row")

    wide = (entry_start.view(np.uint32) & _WIDE_FLAG) != 0
    valid_starts, valid_chunks = _row_streams(degrees, chunk_counts, wide)
    if (np.any(wide & (degrees == 0)) or not np.array_equal(entry_start, valid_starts)
            or not np.array_equal(chunk_start, valid_chunks)
            or int(degrees[wide].sum(dtype=np.int64)) != len(wide_words)
            or int(chunk_counts[~wide].sum(dtype=np.int64)) != len(bases)
            or len(compact_bits) != len(low)):
        raise ValueError("Invalid residual row tags or stream lengths")

    compact_chunks = np.repeat(~wide, chunk_counts)
    compact_columns = low.astype(np.int32) + np.repeat(bases.astype(np.int32), lengths[compact_chunks])
    if len(compact_columns) and int(compact_columns.max()) > 65535:
        raise ValueError("Decoded compact column exceeds the unsigned 16-bit range")

    wide_entries = np.repeat(wide, degrees)
    columns = np.empty(int(bounds[-1]), dtype=np.int32)
    bits = np.empty(len(columns), dtype=np.uint16)
    columns[~wide_entries] = compact_columns
    columns[wide_entries] = (wide_words & 0xffff).astype(np.int32)
    bits[~wide_entries] = compact_bits
    bits[wide_entries] = (wide_words >> 16).astype(np.uint16)
    return torch.from_numpy(columns), torch.from_numpy(bits.view(np.float16))


def _check_once(offsets, columns, values, encoded):
    decoded_columns, decoded_values = decode_residual_rows(offsets, encoded)
    assert torch.equal(columns, decoded_columns)
    assert torch.equal(values.view(torch.int16), decoded_values.view(torch.int16))
    rows = offsets.numel() - 1
    assert encoded.nbytes == (4 * (rows + 1) + 8 * rows + 2 * encoded.bases.numel()
                              + 3 * encoded.low.numel() + 4 * encoded.wide_words.numel())
    assert encoded.savings_bytes == encoded.low.numel() - 8 * rows - 2 * encoded.bases.numel()


def check_codec():
    values_bits = np.array([0, 0x8000, 1, 0x8001, 0x7c00, 0xfc00, 0x7e36, 0xfe69, 0x3555], dtype=np.uint16)
    cases = (
        ("empty matrix", [], [], []),
        ("empty rows", [[], [], []], [0, 0, 0], [0, 0, 0]),
        ("compact rows", [[255, 0, 255, 1], [], [65535, 65280, 65535]], [0, 4, 4], [0, 1, 1]),
        ("only wide rows", [[65535, 0, 65535], [256, 0]], [int(_WIDE_FLAG), int(_WIDE_FLAG) + 3], [0, 0]),
        ("wide tail routes all entries", [[17] * 16 + [60000, 60004], [33] * 16 + [0, 256], [],
                                           [65535, 65279, 0], [512]],
         [0, int(_WIDE_FLAG), 18, int(_WIDE_FLAG) + 18, 18], [0, 2, 2, 2, 2]),
        ("dense and ragged", [list(range(16)), list(range(17)), list(range(35))],
         [0, 16, 33], [0, 1, 3]),
    )
    for label, rows, entry_starts, chunk_starts in cases:
        offsets, columns = _csr(rows)
        values = torch.from_numpy(np.resize(values_bits, columns.numel()).view(np.float16))
        encoded = encode_residual_rows(offsets, columns, values)
        _check_once(offsets, columns, values, encoded)
        expected = np.array(entry_starts, dtype=np.uint32).view(np.int32)
        assert np.array_equal(encoded.entry_start.numpy(), expected), label
        assert encoded.chunk_start.tolist() == chunk_starts, label
        assert encoded.bases.dtype == torch.uint16 and encoded.wide_words.dtype == torch.uint32, label

    rng = np.random.default_rng(4002)
    for _ in range(128):
        rows = []
        for _ in range(int(rng.integers(0, 33))):
            width = int(rng.choice([256, 65536]))
            row = []
            count = int(rng.integers(0, 65))
            for start in range(0, count, CHUNK_SIZE):
                base = int(rng.integers(0, 65537 - width))
                row.extend(rng.integers(base, base + width, size=min(CHUNK_SIZE, count - start)).tolist())
            rows.append(row)
        offsets, columns = _csr(rows)
        values = torch.from_numpy(rng.integers(0, 65536, size=columns.numel(), dtype=np.uint16).view(np.float16))
        _check_once(offsets, columns, values, encode_residual_rows(offsets, columns, values))

    # Both streams must retain even NaN payloads and signed zeros.
    pattern = np.arange(65536, dtype=np.uint16)
    offsets = torch.tensor([0, 65536, 131072], dtype=torch.int32)
    columns = torch.from_numpy(np.concatenate((np.zeros(65536, dtype=np.int32),
                                               np.tile(np.array([0, 65535], dtype=np.int32), 32768))))
    values = torch.from_numpy(np.tile(pattern, 2).view(np.float16))
    _check_once(offsets, columns, values, encode_residual_rows(offsets, columns, values))

    offsets, columns = _csr([[0, 256], [], [65535, 65280, 65535]])
    values = torch.from_numpy(np.resize(values_bits, columns.numel()).view(np.float16))
    encoded = encode_residual_rows(offsets, columns, values)
    for bad in (encoded._replace(entry_start=encoded.entry_start.flip(0)),
                encoded._replace(chunk_start=torch.full_like(encoded.chunk_start, 1)),
                encoded._replace(low=encoded.low[:-1]), encoded._replace(wide_words=encoded.wide_words[:-1])):
        try:
            decode_residual_rows(offsets, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed row streams accepted")
    print("Exact CPU checks passed for row tags, compact/packed streams, 128 random layouts and all value bits.")


def _synthetic_residual(rows, columns, density, seed):
    rng = np.random.default_rng(seed)
    counts = np.empty(rows, dtype=np.int32)
    indices, values = [], []
    for row in range(rows):
        present = rng.random((columns // 4, 4)) < density
        magnitude = rng.random(present.shape)
        selected = np.where(present, magnitude, -1).argsort(axis=-1)[:, -2:]
        np.put_along_axis(present, selected, False, axis=-1)
        entries = np.flatnonzero(present).astype(np.int32)
        weights = np.copysign(magnitude.ravel()[entries], 1 - 2 * (entries % 2)).astype(np.float16)
        indices.append(entries)
        values.append(weights)
        counts[row] = len(entries)
    offsets = np.r_[np.int32(0), counts.cumsum(dtype=np.int32)]
    return torch.from_numpy(offsets), torch.from_numpy(np.concatenate(indices)), torch.from_numpy(np.concatenate(values))


def measure(size, density, seed, repeats):
    offsets, columns, values = _synthetic_residual(size, size, density, seed)
    first = encode_residual_rows(offsets, columns, values)
    _check_once(offsets, columns, values, first)
    column_encoding = encode_residual_columns(offsets, columns)
    encode_ms, decode_ms = [], []
    for _ in range(repeats):
        started = perf_counter_ns()
        encoded = encode_residual_rows(offsets, columns, values)
        encode_ms.append((perf_counter_ns() - started) / 1e6)
        started = perf_counter_ns()
        decoded_columns, decoded_values = decode_residual_rows(offsets, encoded)
        decode_ms.append((perf_counter_ns() - started) / 1e6)
        assert torch.equal(columns, decoded_columns)
        assert torch.equal(values.view(torch.int16), decoded_values.view(torch.int16))
    wide_rows = int((first.entry_start < 0).sum())
    reduction = 100 * first.savings_bytes / first.packed_nbytes
    print(f"{size}x{size} density={density:.2f} seed={seed} entries={columns.numel()} wide_rows={wide_rows} "
          f"wide_entries={first.wide_words.numel()} compact_chunks={first.bases.numel()} "
          f"packed_bytes={first.packed_nbytes} row_codec_bytes={first.nbytes} "
          f"column_codec_bytes={column_encoding.nbytes} reduction={reduction:.2f}% "
          f"encode_median_ms={median(encode_ms):.3f} decode_median_ms={median(decode_ms):.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="Also measure an array of synthetic densities")
    parser.add_argument("--sizes", type=int, nargs="+", default=(1024, 4096))
    parser.add_argument("--densities", type=float, nargs="+", default=(0.60, 0.50, 0.45, 0.40, 0.35, 0.30))
    parser.add_argument("--seed", type=int, default=8726)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if (min(args.sizes) <= 0 or max(args.sizes) > 65536 or any(size % 4 for size in args.sizes)
            or not all(0 <= density <= 1 for density in args.densities) or args.repeats < 1):
        parser.error("sizes must be positive multiples of four, densities must be in [0, 1], and repeats must be positive")
    torch.set_num_threads(1)
    check_codec()
    if args.sweep:
        for size in args.sizes:
            for density in args.densities:
                measure(size, density, args.seed, args.repeats)


if __name__ == "__main__":
    main()
