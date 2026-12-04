"""Append-only eager KV storage for the Granite batch-one decode experiment."""

import torch
import triton
import triton.language as tl
from transformers import Cache
from transformers.cache_utils import DynamicLayer


@triton.jit
def _copy_kv(k, v, dst_k, dst_v, COUNT: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
             KS: tl.constexpr, VS: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
             TILE: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    batch, head, dim = index // (H * D), index // D % H, index % D
    mask = index < COUNT
    keys = tl.load(k + batch * KS[0] + head * KS[1] + dim * KS[3], mask, 0)
    values = tl.load(v + batch * VS[0] + head * VS[1] + dim * VS[3], mask, 0)
    tl.store(dst_k + batch * DK[0] + head * DK[1] + dim * DK[3], keys, mask)
    tl.store(dst_v + batch * DV[0] + head * DV[1] + dim * DV[3], values, mask)


def _append_pair(key_slice, value_slice, key_states, value_states):
    count = key_states.numel()
    with torch.cuda.device(key_states.device):
        _copy_kv[(triton.cdiv(count, 128),)](
            key_states, value_states, key_slice, value_slice, count,
            key_states.shape[1], key_states.shape[-1], key_states.stride(), value_states.stride(),
            key_slice.stride(), value_slice.stride(), 128, num_warps=4,
        )


class PrefixLayer(DynamicLayer):
    """Preallocate capacity while returning only initialized keys and values."""

    supports_early_init = False

    def __init__(self, capacity, *, fuse_copy=False):
        super().__init__()
        if capacity < 1:
            raise ValueError("KV capacity must be positive")
        self.capacity = capacity
        self.fuse_copy = fuse_copy
        self.key_storage = self.value_storage = None

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        stop = start + key_states.shape[-2]
        if stop > self.capacity:
            raise ValueError("KV cache capacity exceeded")
        if not self.is_initialized:
            self.key_storage = key_states.new_empty((*key_states.shape[:-2], self.capacity, key_states.shape[-1]))
            self.value_storage = value_states.new_empty((*value_states.shape[:-2], self.capacity, value_states.shape[-1]))
            self.dtype, self.device = key_states.dtype, key_states.device
            self.is_initialized = True
        key_slice = self.key_storage[..., start:stop, :]
        value_slice = self.value_storage[..., start:stop, :]
        for dest, source in ((key_slice, key_states), (value_slice, value_states)):
            if dest.shape != source.shape or dest.dtype != source.dtype or dest.device != source.device:
                raise ValueError("New KV states must match the preallocated batch, heads and dtype")
        if (self.fuse_copy and key_states.is_cuda and key_states.device == value_states.device
                and key_states.dtype == value_states.dtype == torch.bfloat16 and key_states.ndim == 4
                and key_states.shape == value_states.shape and key_states.shape[-2] == 1
                and key_states.numel() > 0):
            _append_pair(key_slice, value_slice, key_states, value_states)
        else:
            key_slice.copy_(key_states)
            value_slice.copy_(value_states)
        self.keys = self.key_storage[..., :stop, :]
        self.values = self.value_storage[..., :stop, :]
        return self.keys, self.values

    def get_max_length(self):
        return self.capacity

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("This eager KV cache supports appending and reset only")

    lazy_initialization = _unsupported
    reorder_cache = _unsupported
    batch_repeat_interleave = _unsupported
    batch_select_indices = _unsupported
    crop = _unsupported
    offload = _unsupported
    prefetch = _unsupported

    def reset(self):
        super().reset()
        self.key_storage = self.value_storage = None


def prefix_cache(config, capacity, *, fuse_copy=False):
    return Cache(layers=[PrefixLayer(capacity, fuse_copy=fuse_copy)
                         for _ in range(config.num_hidden_layers)])
