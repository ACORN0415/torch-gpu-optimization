"""Prepared batched residual RMSNorm with Granite rounding semantics."""

from ctypes import c_float
import math

import torch
import triton
import triton.language as tl

from linear_splitk import _storage_alias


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
        val = (val * SCALE).to(out.dtype.element_ty).to(tl.float32)
        skip = tl.load(residual + index, lane < D, 0).to(tl.float32)
        cast = (skip + val).to(out.dtype.element_ty)
        tl.store(combined + index, cast, lane < D)
        val = cast.to(tl.float32)
    weight = tl.load(w + lane, lane < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(val * val, 0) * (1.0 / D) + EPS)
    rounded = (val * inv).to(out.dtype.element_ty).to(tl.float32)
    tl.store(out + index, weight * rounded, lane < D)


def prepare_residual_rms_norm(update, residual, weight, *, eps=1e-6, scale=1.0,
                              combined=None, out=None):
    """Bind 2D CUDA inputs and return a reusable callable producing both outputs.

    Update, residual and weight may change values in place. Keep the binding
    and storage alive until work finishes. Order accesses across streams.
    """
    eps, scale = c_float(eps).value, c_float(scale).value
    if (update.ndim != 2 or not update.is_cuda or update.dtype not in (torch.float16, torch.bfloat16)
            or residual.shape != update.shape or weight.shape != (update.shape[1],)
            or not 1 <= update.shape[1] <= 8192 or not math.isfinite(eps) or eps <= 0
            or not math.isfinite(scale)):
        raise ValueError("Expected matching CUDA residual RMSNorm operands, finite scale and positive epsilon")
    if combined is None:
        combined = torch.empty_like(update)
    if out is None:
        out = torch.empty_like(update)
    tensors = (update, residual, weight, combined, out)
    if (combined.shape != update.shape or out.shape != update.shape
            or any(t.device != update.device or t.dtype != update.dtype or not t.is_contiguous() for t in tensors)
            or any(_storage_alias(combined, tensor) for tensor in (update, residual, weight, out))
            or any(_storage_alias(out, tensor) for tensor in (update, residual, weight))):
        raise ValueError("Expected contiguous same-dtype operands and independent output storage")
    result = (combined, out)
    rows, width = update.shape
    if not rows:
        return lambda: result
    device = update.device
    args = (update.detach(), weight.detach(), out.detach(), residual.detach(), combined.detach(),
            width, triton.next_power_of_2(width), eps, True, scale)
    launch = _rms_norm[(rows,)]

    def run():
        if torch.cuda.current_device() == device.index:
            launch(*args, num_warps=4, enable_fp_fusion=False)
        else:
            with torch.cuda.device(device):
                launch(*args, num_warps=4, enable_fp_fusion=False)
        return result

    return run
