"""FP32 CSR sampling without materializing gathered feature matrices."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


TAIL_DESTINATION_LOG2 = tl.constexpr(5)
TAIL_DESTINATION_GROUP = tl.constexpr(1 << TAIL_DESTINATION_LOG2.value)


@triton.jit
def _tail_destination(destinations, edge, valid, destination_bases=None, destination_origin=0):
    if destinations is None:
        dst = edge
    else:
        dst = tl.load(destinations + edge, valid, 0).to(tl.int64)
        if destination_bases is not None:
            group = (edge - destination_origin) >> TAIL_DESTINATION_LOG2
            dst += tl.load(destination_bases + group, valid, 0).to(tl.int64)
    return dst


@triton.jit
def _sum_sampled_features(a, b, row, col, edge_valid, features, K: tl.constexpr,
                          A_PITCH: tl.constexpr, B_PITCH: tl.constexpr):
    valid = edge_valid[:, None] & (features[None, :] < K)
    x = tl.load(a + row[:, None] * A_PITCH + features[None, :], valid, 0).to(tl.float32)
    y = tl.load(b + col[:, None] * B_PITCH + features[None, :], valid, 0).to(tl.float32)
    return tl.sum(x * y, axis=1)


@triton.jit
def _sampled_dot(a, b, rows, cols, out, nnz, K: tl.constexpr, E: tl.constexpr, F: tl.constexpr,
                 destinations=None, row_bases=None, column_high_bits=None, ROW_GROUP: tl.constexpr = None,
                 SUFFIX: tl.constexpr = 0, A_PITCH: tl.constexpr = None, B_PITCH: tl.constexpr = None,
                 edge_indices=None, program_offset=0, destination_bases=None, scale_a=None, scale_b=None):
    tl.static_assert(edge_indices is None or column_high_bits is None)
    tl.static_assert((scale_a is None) == (scale_b is None))
    a_pitch: tl.constexpr = K if A_PITCH is None else A_PITCH
    b_pitch: tl.constexpr = K if B_PITCH is None else B_PITCH
    program = tl.program_id(0) - program_offset
    edge = program.to(tl.int64) * E + tl.arange(0, E)
    edge_valid = edge < nnz
    row = tl.load(rows + edge, edge_valid, 0).to(tl.int64)
    if row_bases is not None:
        if ROW_GROUP is None or ROW_GROUP == E:
            row += tl.load(row_bases + program).to(tl.int64)
        elif E < ROW_GROUP:
            row += tl.load(row_bases + program // (ROW_GROUP // E)).to(tl.int64)
        else:
            row += tl.load(row_bases + edge // ROW_GROUP, edge_valid, 0).to(tl.int64)
    if edge_indices is not None:
        edge = tl.load(edge_indices + edge, edge_valid, 0).to(tl.int64)
    col = tl.load(cols + edge, edge_valid, 0).to(tl.int64)
    if column_high_bits is not None:
        word = tl.load(column_high_bits + program // (32 // E)).to(tl.uint32, bitcast=True)
        high = ((word >> (edge % 32).to(tl.uint32)) & 1).to(tl.int64)
        col += high << 16
    value = _sum_sampled_features(a, b, row, col, edge_valid, tl.arange(0, F), K, a_pitch, b_pitch)
    if SUFFIX:
        value += _sum_sampled_features(a, b, row, col, edge_valid, F + tl.arange(0, SUFFIX), K, a_pitch, b_pitch)
    if scale_a is not None:
        left_scale = tl.load(scale_a + row, edge_valid, 0)
        right_scale = tl.load(scale_b + col, edge_valid, 0)
        value *= left_scale * right_scale
    dst = _tail_destination(destinations, edge, edge_valid, destination_bases)
    tl.store(out + dst, value, edge_valid)


@triton.jit
def _sampled_dot_csr(a, b, offsets, cols, out, plan, K: tl.constexpr, E: tl.constexpr,
                     F: tl.constexpr, TILED: tl.constexpr, A_PITCH: tl.constexpr, B_PITCH: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    if TILED:
        row = tl.load(plan + pid * 2).to(tl.int64)
        start = tl.load(plan + pid * 2 + 1).to(tl.int64)
        if start == -1:
            start = tl.load(offsets + row).to(tl.int64)
        stop = tl.minimum(tl.load(offsets + row + 1).to(tl.int64), start + E)
    else:
        row = pid
        start = tl.load(offsets + row).to(tl.int64)
        stop = tl.load(offsets + row + 1).to(tl.int64)
    if start < stop:
        feature = tl.arange(0, F)
        x = tl.load(a + row * A_PITCH + feature, feature < K, 0).to(tl.float32)
        for base in range(start, stop, E):
            edge = base + tl.arange(0, E)
            col = tl.load(cols + edge, edge < stop, 0).to(tl.int64)
            valid = (edge[:, None] < stop) & (feature[None, :] < K)
            y = tl.load(b + col[:, None] * B_PITCH + feature[None, :], valid, 0).to(tl.float32)
            tl.store(out + edge, tl.sum(x[None, :] * y, axis=1), edge < stop)


def _has_pitched_rows(tensor):
    return (tensor.layout == torch.strided and not tensor.is_neg()
            and (tensor.is_contiguous() or (tensor.stride(1) == 1 and tensor.stride(0) >= tensor.shape[1])))


def _validate(a, b, index, cols, *, low_precision=False, index_dtype=torch.int32, column_dtype=torch.int32,
              allow_pitched=False):
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]
            or not 1 <= a.shape[1] <= 1024):
        raise ValueError("Expected two matrices with a common feature width in [1, 1024]")
    if index.ndim != 1 or cols.ndim != 1:
        raise ValueError("Expected one-dimensional CSR indices")
    allowed = (torch.float32, torch.float16, torch.bfloat16) if low_precision else (torch.float32,)
    if a.dtype not in allowed or b.dtype != a.dtype:
        raise ValueError("Expected matching supported feature dtype")
    for tensor in (a, b):
        valid_layout = _has_pitched_rows(tensor) if allow_pitched else tensor.is_contiguous()
        if not tensor.is_cuda or tensor.device != a.device or not valid_layout:
            raise ValueError("Expected compatible feature layouts on the same CUDA device")
    for tensor, dtype in ((index, index_dtype), (cols, column_dtype)):
        if tensor.dtype != dtype or tensor.device != a.device or not tensor.is_contiguous():
            raise ValueError("Expected contiguous CSR indices on the feature device")


def sampled_dot(a, b, rows, cols, *, edges_per_program=8, num_warps=4):
    """Return FP32 sampled dots for valid IDs and matching FP32, FP16 or BF16 features."""
    _validate(a, b, rows, cols, low_precision=True)
    if rows.shape != cols.shape:
        raise ValueError("Expected matching vectors of CSR row and column IDs")
    if (type(edges_per_program) is not int or edges_per_program not in (4, 8, 16, 32)
            or type(num_warps) is not int or num_warps not in (1, 2, 4)):
        raise ValueError("Expected a supported edge tile and warp count")
    out = torch.empty(rows.shape, device=a.device, dtype=torch.float32)
    if rows.numel():
        with torch.cuda.device(a.device):
            _sampled_dot[(triton.cdiv(rows.numel(), edges_per_program),)](
                a, b, rows, cols, out, rows.numel(), a.shape[1], edges_per_program,
                triton.next_power_of_2(a.shape[1]), num_warps=num_warps,
            )
    return out



class CompactRows(NamedTuple):
    row_count: int
    edges_per_program: int
    rows: torch.Tensor
    bases: torch.Tensor | None

    def to(self, device):
        bases = self.bases.to(device) if self.bases is not None else None
        return CompactRows(self.row_count, self.edges_per_program, self.rows.to(device), bases)

    @property
    def nbytes(self):
        size = self.rows.numel() * self.rows.element_size()
        return size if self.bases is None else size + self.bases.numel() * self.bases.element_size()


def make_compact_rows(offsets, *, edges_per_program=32):
    """Encode sorted CSR row IDs as one base per edge tile plus deltas."""
    if (offsets.ndim != 1 or not offsets.numel() or offsets.device.type != "cpu"
            or offsets.dtype != torch.int32 or type(edges_per_program) is not int
            or edges_per_program not in (4, 8, 16, 32)
            or offsets.numel() - 1 > torch.iinfo(torch.int32).max):
        raise ValueError("Expected CPU int32 CSR offsets and a supported edge tile")
    counts = offsets.diff()
    if offsets[0].item() != 0 or (offsets[1:] < offsets[:-1]).any().item():
        raise ValueError("Expected nondecreasing CSR offsets starting at zero")
    row_count = offsets.numel() - 1
    rows = torch.arange(row_count, dtype=torch.int32).repeat_interleave(counts, output_size=offsets[-1].item())
    rows, bases = _encode_row_tiles(rows, edges_per_program, ordered=True)
    return CompactRows(row_count, edges_per_program, rows, bases)


def _encode_row_tiles(rows, edges_per_program, *, ordered):
    """Encode an owned CPU row vector with per-program bases."""
    if not rows.numel():
        return rows, None
    bases = rows[::edges_per_program].clone(memory_format=torch.contiguous_format)
    complete, remainder = divmod(rows.numel(), edges_per_program)
    complete_end = complete * edges_per_program
    tiles = rows[:complete_end].view(complete, edges_per_program)
    if not ordered:
        if complete:
            bases[:complete] = tiles.amin(dim=1)
        if remainder:
            bases[-1] = rows[complete_end:].min()
    maxima = tiles[:, -1] if ordered else tiles.amax(dim=1)
    largest = (maxima - bases[:complete]).max().item() if complete else 0
    if remainder:
        tail_max = rows[-1] if ordered else rows[complete_end:].max()
        largest = max(largest, tail_max.item() - bases[-1].item())
    if largest > 65535:
        return rows, None

    tiles.sub_(bases[:complete, None])
    if remainder:
        rows[complete_end:].sub_(bases[-1])
    dtype = torch.uint8 if largest <= 255 else torch.uint16
    return rows.to(dtype), bases



def _column_maximum(cols, column_count):
    if (cols.device.type != "cpu" or cols.ndim != 1 or cols.dtype != torch.int32
            or type(column_count) is not int or column_count < 0):
        raise ValueError("Expected CPU int32 column IDs and a nonnegative column count")
    if not cols.numel():
        return -1
    bounds = torch.aminmax(cols)
    minimum, maximum = bounds.min.item(), bounds.max.item()
    if minimum < 0 or maximum >= column_count:
        raise ValueError("SDDMM column ID is outside the feature matrix")
    return maximum


def _compact_columns_for_max(cols, maximum):
    if 0 <= maximum <= 255:
        return cols.to(torch.uint8).contiguous()
    if 0 <= maximum <= 65535:
        return cols.to(torch.uint16).contiguous()
    return cols.contiguous()


def compact_columns(cols, column_count):
    """Return contiguous CPU column IDs in the smallest direct integer dtype.

    The int32 fallback may share storage with the supplied immutable IDs.
    """
    return _compact_columns_for_max(cols, _column_maximum(cols, column_count))


def pack_columns_17(cols, column_count):
    """Return low column IDs and, when needed, a high-bit mask per 32 edges.

    Up to 16 bits use direct uint8 or uint16 encoding. More than 17 bits
    use the contiguous int32 fallback. Transfer both returned tensors when
    the high-bit buffer is present.
    """
    maximum = _column_maximum(cols, column_count)
    if not 65536 <= maximum <= 131071:
        return _compact_columns_for_max(cols, maximum), None
    upper = cols.bitwise_right_shift(16)
    complete, remainder = divmod(cols.numel(), 32)
    shifts = torch.arange(32, dtype=torch.int32)
    full = upper[:complete * 32].view(complete, 32)
    full.bitwise_left_shift_(shifts)
    masks = full.sum(dim=1, dtype=torch.int32)
    if remainder:
        last = upper[complete * 32:].bitwise_left_shift_(shifts[:remainder])
        masks = torch.cat((masks, last.sum(dtype=torch.int32).view(1)))
    return cols.to(torch.uint16).contiguous(), masks


def sampled_dot_compact(a, b, plan, cols, *, num_warps=2, column_high_bits=None):
    """Return FP32 samples using a trusted, unchanged plan for the given CSR order.

    Column IDs may be int32, uint8 or uint16. Supply column_high_bits only
    for the uint16 low words from pack_columns_17. Decoded IDs must index b.
    """
    if cols.dtype not in (torch.int32, torch.uint8, torch.uint16):
        raise ValueError("Expected int32, uint8 or uint16 column IDs")
    _validate(a, b, plan.rows, cols, low_precision=True, index_dtype=plan.rows.dtype, column_dtype=cols.dtype)
    edges = plan.edges_per_program
    programs = triton.cdiv(cols.numel(), edges) if type(edges) is int and edges in (4, 8, 16, 32) else 0
    bases = plan.bases
    if (plan.row_count != a.shape[0] or plan.rows.shape != cols.shape
            or type(edges) is not int or edges not in (4, 8, 16, 32)
            or type(num_warps) is not int or num_warps not in (1, 2, 4)
            or (bases is None and plan.rows.dtype != torch.int32)
            or (bases is not None and (plan.rows.dtype not in (torch.uint8, torch.uint16)
                                      or bases.shape != (programs,) or bases.dtype != torch.int32
                                      or bases.device != a.device or not bases.is_contiguous()))):
        raise ValueError("Expected a compatible GPU compact row plan")
    if column_high_bits is not None and (
        cols.dtype != torch.uint16 or column_high_bits.dtype != torch.int32
        or column_high_bits.device != a.device or not column_high_bits.is_contiguous()
        or column_high_bits.shape != (triton.cdiv(cols.numel(), 32),)
    ):
        raise ValueError("Expected one contiguous CUDA int32 high-bit mask per 32 uint16 columns")
    output = torch.empty(cols.shape, dtype=torch.float32, device=a.device)
    if programs:
        with torch.cuda.device(a.device):
            _sampled_dot[(programs,)](a, b, plan.rows, cols, output, cols.numel(), a.shape[1], edges,
                                      triton.next_power_of_2(a.shape[1]), row_bases=bases,
                                      column_high_bits=column_high_bits, num_warps=num_warps)
    return output


def sampled_dot_csr(a, b, offsets, cols, *, plan=None, num_warps=4):
    """Compute FP32 sampled dots from valid CUDA CSR offsets and column IDs.

    Offsets start at zero, are nondecreasing, and end at cols.numel().
    Column IDs must index b. An optional plan must come from
    make_segment_plan for these offsets and a segment size of 16. Rebuild
    the plan when the offsets change. Feature rows may have separate
    strides, with consecutive columns and no overlap between rows.
    """
    _validate(a, b, offsets, cols, low_precision=True, allow_pitched=True)
    if type(num_warps) is not int or num_warps not in (1, 2, 4):
        raise ValueError("Expected a supported warp count")
    if offsets.numel() != a.shape[0] + 1:
        raise ValueError("Expected one CSR offset per row plus a terminal offset")
    if plan is not None and (
        plan.ndim != 2 or plan.shape[1] != 2 or plan.dtype != torch.int32
        or plan.device != a.device or not plan.is_contiguous()
        or (cols.numel() > 0 and plan.shape[0] == 0)
    ):
        raise ValueError("Expected a contiguous CUDA int32 (row, start) tile plan")
    out = torch.empty(cols.shape, device=a.device, dtype=torch.float32)
    if cols.numel():
        with torch.cuda.device(a.device):
            programs = a.shape[0] if plan is None else plan.shape[0]
            _sampled_dot_csr[(programs,)](
                a, b, offsets, cols, out, plan, a.shape[1], 16, triton.next_power_of_2(a.shape[1]),
                plan is not None, a.stride(0), b.stride(0), num_warps=num_warps,
            )
    return out
