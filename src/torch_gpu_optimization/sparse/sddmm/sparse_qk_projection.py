"""Packed Q/K projection for inference with a shared input matrix."""

from typing import NamedTuple

import torch

from torch_gpu_optimization.linear.linear_splitk import _storage_alias


class PackedQKProjection(NamedTuple):
    weight: torch.Tensor
    width: int
    block_width: int


@torch.no_grad()
def prepare_qk_projection(query_weight, key_weight, *, alignment=16):
    """Pack [input width, feature width] weights for one GEMM.

    Alignment controls the starting column of the key block and the
    row strides of the resulting query and key views. Reuse the packed
    copy while both projection weights are fixed.
    """
    if (not isinstance(query_weight, torch.Tensor) or not isinstance(key_weight, torch.Tensor)
            or query_weight.ndim != 2 or min(query_weight.shape) < 1 or key_weight.shape != query_weight.shape
            or not query_weight.is_cuda or key_weight.device != query_weight.device
            or query_weight.dtype not in (torch.float16, torch.bfloat16) or key_weight.dtype != query_weight.dtype
            or query_weight.layout != torch.strided or key_weight.layout != torch.strided
            or type(alignment) is not int or alignment not in (1, 16, 32)):
        raise ValueError("Expected matching CUDA FP16/BF16 projection weights and a supported alignment")
    reduction, width = query_weight.shape
    block_width = (width + alignment - 1) // alignment * alignment
    weight = torch.empty((reduction, 2 * block_width), device=query_weight.device, dtype=query_weight.dtype)
    weight[:, :width].copy_(query_weight)
    weight[:, block_width:block_width + width].copy_(key_weight)
    if width != block_width:
        weight[:, width:block_width].zero_()
        weight[:, block_width + width:].zero_()
    return PackedQKProjection(weight, width, block_width)


def _projection_views(x, projection, out):
    if not isinstance(projection, PackedQKProjection):
        raise ValueError("Expected a prepared Q/K projection")
    weight, width, block_width = projection
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 2 or not weight.is_contiguous()
            or type(width) is not int or type(block_width) is not int
            or not 1 <= width <= block_width or weight.shape[1] != 2 * block_width
            or not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != weight.shape[0]
            or x.layout != torch.strided or not x.is_cuda or x.device != weight.device
            or x.dtype not in (torch.float16, torch.bfloat16) or x.dtype != weight.dtype):
        raise ValueError("Expected a compatible CUDA FP16/BF16 input matrix and Q/K projection")
    shape = (x.shape[0], 2 * block_width)
    if out is None:
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
    elif (not isinstance(out, torch.Tensor) or out.layout != torch.strided or out.shape != shape
          or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous()
          or out.requires_grad or out.is_neg() or _storage_alias(out, x) or _storage_alias(out, weight)):
        raise ValueError("Expected a non-aliasing contiguous Q/K output buffer")
    return out, (out[:, :width], out[:, block_width:block_width + width])


@torch.no_grad()
def project_qk(x, projection, *, out=None):
    """Project one inference input to two co-stored feature views."""
    out, views = _projection_views(x, projection, out)
    torch.mm(x, projection.weight, out=out)
    return views


def bind_project_qk(x, projection, *, out):
    """Bind a reusable inference launch and return it with its query/key views.

    Keep inputs, packed weights and the output buffer alive. Warm the launch
    before capturing it. Calls overwrite both feature views.
    """
    if out is None:
        raise ValueError("Binding requires preallocated Q/K output")
    out, views = _projection_views(x, projection, out)

    @torch.no_grad()
    def run():
        torch.mm(x, projection.weight, out=out)
        return views

    return run, views
