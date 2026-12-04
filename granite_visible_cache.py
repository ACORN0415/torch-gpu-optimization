"""Append-only eager KV storage for the Granite batch-one decode experiment."""

from transformers import Cache
from transformers.cache_utils import DynamicLayer


class PrefixLayer(DynamicLayer):
    """Preallocate capacity while returning only initialized keys and values."""

    def __init__(self, capacity):
        super().__init__()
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
        self.key_storage[..., start:stop, :].copy_(key_states)
        self.value_storage[..., start:stop, :].copy_(value_states)
        self.keys = self.key_storage[..., :stop, :]
        self.values = self.value_storage[..., :stop, :]
        return self.keys, self.values

    def reset(self):
        super().reset()
        self.key_storage = self.value_storage = None


def prefix_cache(config, capacity):
    return Cache(layers=[PrefixLayer(capacity) for _ in range(config.num_hidden_layers)])
