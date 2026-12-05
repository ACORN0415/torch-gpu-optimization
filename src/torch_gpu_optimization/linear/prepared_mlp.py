"""Reusable two-layer CUDA inference MLP with fused up-projection GELU."""

from torch_gpu_optimization.linear.linear_splitk import _storage_alias, prepare_linear


def prepare_mlp(a, up_weight, down_weight, *, up_bias=None, down_bias=None,
                gelu="tanh", residual=None, up_tile_n=32, down_tile_n=32, out=None):
    """Prepare down(GELU(up(a))), with optional residual, binding fixed tensors and one hidden buffer.

    The result is overwritten on each call. Update input values in place.
    Keep the binding and all its storage alive until GPU work completes,
    and explicitly order producers, launches and consumers across streams.
    """
    if gelu not in ("none", "tanh"):
        raise ValueError("Expected an erf or tanh GELU approximation")
    if out is not None and any(
        tensor is not None and _storage_alias(out, tensor)
        for tensor in (a, up_weight, up_bias)
    ):
        raise ValueError("Output must not alias any MLP input")
    if (a.ndim != 2 or up_weight.ndim != 2 or down_weight.ndim != 2
            or a.shape[1] != up_weight.shape[1] or up_weight.shape[0] != down_weight.shape[1]):
        raise ValueError("Expected compatible two-dimensional MLP input and weights")
    hidden = a.new_empty((a.shape[0], up_weight.shape[0]))
    up = prepare_linear(a, up_weight, bias=up_bias, gelu=gelu, tile_n=up_tile_n, out=hidden)
    down = prepare_linear(hidden, down_weight, bias=down_bias, residual=residual, tile_n=down_tile_n, out=out)

    def run():
        up()
        return down()

    return run
