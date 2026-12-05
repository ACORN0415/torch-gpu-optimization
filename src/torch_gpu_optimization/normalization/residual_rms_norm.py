"""Prepared batched residual RMSNorm with Granite rounding semantics."""

from ctypes import c_float
import math

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias


@triton.jit
def _combine_tile(val, skip, combined, index, valid, SCALE: tl.constexpr, DTYPE: tl.constexpr):
    scaled = (val * SCALE).to(DTYPE).to(tl.float32)
    rounded = (skip + scaled).to(DTYPE)
    if combined is not None:
        tl.store(combined + index, rounded, valid)
    return rounded.to(tl.float32)


@triton.jit
def _normalize_tile(val, weight, out, index, valid, D: tl.constexpr,
                    EPS: tl.constexpr, AXIS: tl.constexpr):
    inv = tl.rsqrt(tl.sum(val * val, AXIS) * (1.0 / D) + EPS)
    rounded = (val * tl.expand_dims(inv, AXIS)).to(out.dtype.element_ty).to(tl.float32)
    tl.store(out + index, weight * rounded, valid)


@triton.jit
def _rms_norm(x, w, out, residual, combined, D: tl.constexpr, BLOCK: tl.constexpr,
              EPS: tl.constexpr, ADD_RESIDUAL: tl.constexpr = False, SCALE: tl.constexpr = 1.0,
              EXPERTS: tl.constexpr = 0, EXPERT_TILE: tl.constexpr = 1):
    lane = tl.arange(0, BLOCK)
    index = tl.program_id(0).to(tl.int64) * D + lane
    if EXPERTS:
        expert = tl.arange(0, EXPERT_TILE)
        rows = tl.load(x + expert[:, None] * D + lane[None, :],
                       (expert[:, None] < EXPERTS) & (lane[None, :] < D), 0)
        val = tl.sum(rows.to(tl.float32), 0).to(out.dtype.element_ty).to(tl.float32)
    else:
        val = tl.load(x + index, lane < D, 0).to(tl.float32)
    if ADD_RESIDUAL:
        skip = tl.load(residual + index, lane < D, 0).to(tl.float32)
        val = _combine_tile(val, skip, combined, index, lane < D, SCALE, out.dtype.element_ty)
    weight = tl.load(w + lane, lane < D, 0).to(tl.float32)
    _normalize_tile(val, weight, out, index, lane < D, D, EPS, 0)


@triton.jit
def _rms_norm_group(x, w, out, residual, combined, rows, D: tl.constexpr,
                    BLOCK: tl.constexpr, R: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    lane = tl.arange(0, BLOCK)
    index = row[:, None] * D + lane[None, :]
    valid = (row[:, None] < rows) & (lane[None, :] < D)
    val = tl.load(x + index, valid, 0).to(tl.float32)
    skip = tl.load(residual + index, valid, 0).to(tl.float32)
    val = _combine_tile(val, skip, combined, index, valid, SCALE, out.dtype.element_ty)
    weight = tl.load(w + lane, lane < D, 0).to(tl.float32)
    _normalize_tile(val, weight[None, :], out, index, valid, D, EPS, 1)


def prepare_residual_rms_norm(update, residual, weight, *, eps=1e-6, scale=1.0,
                              combined=None, out=None, rows_per_program=1, num_warps=4, return_combined=True):
    """Bind 2D CUDA inputs and return a reusable callable.

    By default it returns (combined, normalized). With return_combined=False
    it only returns the normalized output and does not store the residual sum.

    Update, residual and weight may change values in place. Keep the binding
    and storage alive until work finishes. Order accesses across streams.
    """
    eps, scale = c_float(eps).value, c_float(scale).value
    if (update.ndim != 2 or not update.is_cuda or update.dtype not in (torch.float16, torch.bfloat16)
            or residual.shape != update.shape or weight.shape != (update.shape[1],)
            or not 1 <= update.shape[1] <= 8192 or not math.isfinite(eps) or eps <= 0
            or not math.isfinite(scale)):
        raise ValueError("Expected matching CUDA residual RMSNorm operands, finite scale and positive epsilon")
    if type(rows_per_program) is not int or rows_per_program not in (1, 2, 4):
        raise ValueError("Expected 1, 2 or 4 rows per program")
    if type(num_warps) is not int or num_warps not in (1, 2, 4):
        raise ValueError("Expected 1, 2 or 4 warps per program")
    if not return_combined and combined is not None:
        raise ValueError("A combined output buffer requires return_combined=True")
    if return_combined and combined is None:
        combined = torch.empty_like(update)
    if out is None:
        out = torch.empty_like(update)
    tensors = (update, residual, weight, out)
    if (out.shape != update.shape
            or any(t.device != update.device or t.dtype != update.dtype or not t.is_contiguous() for t in tensors)
            or any(_storage_alias(out, tensor) for tensor in (update, residual, weight))):
        raise ValueError("Expected contiguous same-dtype operands and independent output storage")
    if combined is not None and (
        combined.shape != update.shape or combined.device != update.device or combined.dtype != update.dtype
        or not combined.is_contiguous() or any(_storage_alias(combined, tensor) for tensor in tensors)
    ):
        raise ValueError("Expected an independent, contiguous residual sum buffer matching the input")
    result = (combined, out) if return_combined else out
    rows, width = update.shape
    if not rows:
        return lambda: result
    device = update.device
    tensors = (update.detach(), weight.detach(), out.detach(), residual.detach(), combined.detach() if combined is not None else None)
    block = triton.next_power_of_2(width)
    if rows_per_program == 1:
        args = (*tensors, width, block, eps, True, scale)
        launch = _rms_norm[(rows,)]
    else:
        args = (*tensors, rows, width, block, rows_per_program, eps, scale)
        launch = _rms_norm_group[(triton.cdiv(rows, rows_per_program),)]

    def run():
        if torch.cuda.current_device() == device.index:
            launch(*args, num_warps=num_warps, enable_fp_fusion=False)
        else:
            with torch.cuda.device(device):
                launch(*args, num_warps=num_warps, enable_fp_fusion=False)
        return result

    return run
