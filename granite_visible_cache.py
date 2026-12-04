"""Append-only eager KV storage for the Granite batch-one decode experiment."""

from transformers import Cache
from transformers.cache_utils import DynamicLayer


class PrefixLayer(DynamicLayer):
    """Preallocate capacity while returning only initialized keys and values."""

    supports_early_init = False

    def __init__(self, capacity):
        super().__init__()
        if capacity < 1:
            raise ValueError("KV capacity must be positive")
        self.capacity = capacity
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


def prefix_cache(config, capacity):
    return Cache(layers=[PrefixLayer(capacity) for _ in range(config.num_hidden_layers)])
