from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from torch_gpu_optimization.sparse.attention.sparse_attention_plan_cache import cached_attention_window_plan

offsets = torch.arange(17, dtype=torch.int32) * 16
columns = torch.arange(16, dtype=torch.int32).repeat(16)
shape = (16, 20)


def equal(a, b):
    assert a.tile_groups == b.tile_groups and a.buckets.bands == b.buckets.bands
    for lhs, rhs in zip(a._tensors(), b._tensors(), strict=True):
        torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)


with TemporaryDirectory() as directory:
    def load(edges=columns, *, key_tile=32):
        return cached_attention_window_plan(offsets, edges, shape, cache_dir=directory,
                                            key_tile=key_tile, compact_keys=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        plans = list(pool.map(lambda _: load(), range(4)))
    reference = plans[0]
    for plan in plans:
        equal(reference, plan)
    files = list(Path(directory).glob("*.npz"))
    assert len(files) == 1
    path = files[0]

    changed = columns.clone()
    changed[15] = 16
    assert not torch.equal(load(changed).columns, reference.columns)
    assert load(key_tile=64).tile_groups != reference.tile_groups
    assert len(list(Path(directory).glob("*.npz"))) == 3

    with np.load(path, allow_pickle=False) as source:
        data = {k: source[k] for k in source.files}
    data["columns"][0] += 1
    np.savez(path, **data)
    equal(reference, load())
    np.savez(path, metadata="null")
    equal(reference, load())
    path.write_bytes(b"truncated")
    equal(reference, load())

print("Plan cache: concurrent publication, mask/options invalidation and corruption recovery passed")
