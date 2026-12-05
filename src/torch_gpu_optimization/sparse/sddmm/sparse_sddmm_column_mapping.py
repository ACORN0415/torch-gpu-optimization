"""Encode exact 16-by-16 SDDMM tile destination maps by occupied column."""

from functools import cache
from typing import NamedTuple

import numpy as np
import torch


TILE_SIZE = 16
TILE_CELLS = TILE_SIZE * TILE_SIZE
ABSENT = -1
_MASK_BITS = np.int64(0xFFFF)
_RESERVED_BITS = np.int64(0xFFFF0000)
_INT32_MAX = np.iinfo(np.int32).max
_ROW_BITS = np.arange(TILE_SIZE, dtype=np.int64)


class ColumnBitmapMap(NamedTuple):
    """One int64 header per tile column and one int32 index per present cell."""

    headers: torch.Tensor
    destinations: torch.Tensor

    @property
    def explicit_nbytes(self):
        return self.headers.shape[0] * TILE_CELLS * 4

    @property
    def nbytes(self):
        return self.headers.nbytes + self.destinations.nbytes

    @property
    def savings_bytes(self):
        return self.explicit_nbytes - self.nbytes


def _cpu_array(tensor, dtype, name):
    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
            or tensor.layout != torch.strided or tensor.dtype != dtype):
        raise ValueError(f"Expected {name} as a CPU {dtype} tensor")
    return tensor.resolve_neg().numpy()


def _check_counts(valid, expected_valid, nnz):
    if not 0 <= valid <= _INT32_MAX:
        raise ValueError("Compact destination count must fit signed int32")
    if expected_valid is not None and (type(expected_valid) is not int or valid != expected_valid):
        raise ValueError("Unexpected number of valid tile destinations")
    if nnz is not None and (type(nnz) is not int or not 0 <= nnz <= _INT32_MAX):
        raise ValueError("Expected an int32-sized CSR output")


def _column_offsets(present, expected_valid, nnz):
    count = present.sum(axis=-1, dtype=np.int64)
    end = count.ravel().cumsum(dtype=np.int64)
    valid = int(end[-1]) if end.size else 0
    _check_counts(valid, expected_valid, nnz)
    return end.reshape(count.shape) - count


def encode_column_bitmap(mapping, *, expected_valid=None, nnz=None):
    """Encode explicit int32 maps from either (T, 256) or (T, 16, 16).

    Bit r in header[ tile, column ] marks a present row r. Bits 16–31 are
    zero and bits 32–63 store the starting index in the destination stream.
    The stream order is tile, column, row. Only -1 is an absent sentinel.
    Nonnegative ordinal values are copied verbatim, without sorting or
    deduplicating. Supply nnz to validate that all ordinals index the output.
    """
    explicit = _cpu_array(mapping, torch.int32, "the explicit destination map")
    if explicit.ndim == 2 and explicit.shape[1] == TILE_CELLS:
        explicit = explicit.reshape(-1, TILE_SIZE, TILE_SIZE)
    elif explicit.ndim != 3 or explicit.shape[1:] != (TILE_SIZE, TILE_SIZE):
        raise ValueError("Expected a map shaped (tiles, 256) or (tiles, 16, 16)")
    if np.any(explicit < ABSENT):
        raise ValueError("Only -1 is a valid absent sentinel")

    by_column = explicit.swapaxes(1, 2)
    present = by_column != ABSENT
    starts = _column_offsets(present, expected_valid, nnz)
    destinations = by_column[present]
    if nnz is not None and destinations.size and int(destinations.max()) >= nnz:
        raise ValueError("Destination ordinal exceeds the CSR output")
    masks = (present.astype(np.int64) << _ROW_BITS).sum(axis=-1, dtype=np.int64)
    headers = (starts << 32) | masks
    return ColumnBitmapMap(torch.from_numpy(headers), torch.from_numpy(destinations))


@cache
def _row_popcounts():
    return np.fromiter(map(int.bit_count, range(1 << TILE_SIZE)), dtype=np.uint8)


def _encode_column_bitmap_edges(tile_ids, lanes, destinations, tile_count):
    """Encode validated, unique tile/lane coordinates with int32 destinations."""
    _check_counts(len(destinations), None, None)
    popcounts = _row_popcounts()
    masks = np.zeros(tile_count * TILE_SIZE, dtype=np.uint16)
    chunk_size = 1 << 17

    def edge_columns(start):
        stop = start + chunk_size
        cells = lanes[start:stop]
        columns = tile_ids[start:stop].astype(np.intp) * TILE_SIZE + cells % TILE_SIZE
        row_bits = np.left_shift(np.uint16(1), (cells // TILE_SIZE).astype(np.uint16))
        return columns, row_bits

    for start in range(0, len(destinations), chunk_size):
        columns, row_bits = edge_columns(start)
        np.bitwise_or.at(masks, columns, row_bits)
    sizes = popcounts[masks]
    starts = sizes.cumsum(dtype=np.int32) - sizes
    stream = np.empty_like(destinations)
    for start in range(0, len(destinations), chunk_size):
        columns, row_bits = edge_columns(start)
        ranks = popcounts[masks[columns] & (row_bits - 1)]
        stream[starts[columns] + ranks] = destinations[start:start + chunk_size]
    headers = ((starts.astype(np.int64) << 32) | masks).reshape(tile_count, TILE_SIZE)
    return ColumnBitmapMap(torch.from_numpy(headers), torch.from_numpy(stream))


def decode_column_bitmap(encoded, *, expected_valid=None, nnz=None):
    """Decode into the original row-major (tiles, 256) int32 form."""
    headers = _cpu_array(encoded.headers, torch.int64, "column headers")
    destinations = _cpu_array(encoded.destinations, torch.int32, "the compact stream")
    if headers.ndim != 2 or headers.shape[1:] != (TILE_SIZE,) or destinations.ndim != 1:
        raise ValueError("Expected (tiles, 16) headers and a one-dimensional stream")
    if np.any(headers < 0) or np.any(headers & _RESERVED_BITS):
        raise ValueError("Invalid sign or reserved bits in a column header")
    if np.any(destinations < 0):
        raise ValueError("The compact stream must contain only real CSR ordinals")
    masks = headers & _MASK_BITS
    present = ((masks[..., None] >> _ROW_BITS) & 1) != 0
    starts = headers >> 32
    expected = _column_offsets(present, expected_valid, nnz)
    if (not np.array_equal(starts, expected) or int(present.sum(dtype=np.int64)) != len(destinations)):
        raise ValueError("Header masks, stream starts and destination count disagree")
    if nnz is not None and destinations.size and int(destinations.max()) >= nnz:
        raise ValueError("Destination ordinal exceeds the CSR output")

    # Likewise, each GPU lane addresses column_start + popcount(rows before it).
    rank = present.cumsum(axis=-1, dtype=np.int64) - 1
    compact_indices = (starts[..., None] + rank)[present]
    by_column = np.full(present.shape, ABSENT, dtype=np.int32)
    by_column[present] = destinations[compact_indices]
    explicit = np.ascontiguousarray(by_column.swapaxes(1, 2)).reshape(len(headers), TILE_CELLS)
    return torch.from_numpy(explicit)
