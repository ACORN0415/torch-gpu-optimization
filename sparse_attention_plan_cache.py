"""Persistent CPU plans for immutable CSR attention masks."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from sparse_attention_hybrid import AttentionWindowPlan, make_attention_window_plan
from sparse_row_softmax import RowBuckets


_FORMAT = 1
_TENSORS = ("starts", "columns", "masks", "offsets", "remaining", "row_ids", "empty_rows")


def _cache_key(offsets, columns, shape, options):
    if (offsets.ndim != 1 or columns.ndim != 1
            or any(t.device.type != "cpu" or t.dtype != torch.int32 for t in (offsets, columns))):
        raise ValueError("Attention cache expects CPU int32 CSR tensors")
    identity = (_FORMAT, shape, offsets.numel(), columns.numel(), options)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for tensor in (offsets, columns):
        digest.update(tensor.contiguous().numpy())
    return digest.hexdigest()


def _read_plan(path, key):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"].item()))
        if meta["key"] != key or meta["format"] != _FORMAT:
            raise ValueError("Plan cache identity mismatch")
        starts, columns, masks, offsets, remaining, rows, empty = map(
            lambda name: torch.from_numpy(data[name]), _TENSORS,
        )
    if any(t.ndim != 1 or t.dtype != torch.int32 for t in (starts, masks, offsets, remaining, rows, empty)):
        raise ValueError("Invalid cache index tensors")
    if columns.ndim != 1 or columns.dtype not in (torch.int16, torch.int32):
        raise ValueError("Invalid cache key tensor")
    buckets = RowBuckets(*meta["bucket_counts"], rows, tuple(map(tuple, meta["bands"])))
    return AttentionWindowPlan(tuple(meta["shape"]), meta["covered_edges"],
                               tuple(map(tuple, meta["tile_groups"])),
                               starts, columns, masks, offsets, remaining, buckets, empty)


def _write_plan(path, key, plan):
    meta = dict(format=_FORMAT, key=key, shape=plan.shape, covered_edges=plan.covered_edges,
                tile_groups=plan.tile_groups, bucket_counts=plan.buckets[:3], bands=plan.buckets.bands)
    arrays = {name: tensor.numpy() for name, tensor in zip(_TENSORS, plan._tensors(), strict=True)}
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, metadata=np.asarray(json.dumps(meta)), **arrays)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def cached_attention_window_plan(offsets, columns, shape, *, cache_dir, minimum=128, key_tile=32,
                                 adaptive_keys=False, compact_keys=False):
    """Reuse or build a CPU plan in a trusted, application-owned cache directory.

    Input CSR and planning options determine the cache identity. Plans are
    immutable snapshots. Concurrent misses may build twice but publish whole
    files. Cache directories should only contain this application's files.
    """
    options = dict(minimum=minimum, key_tile=key_tile, adaptive_keys=adaptive_keys, compact_keys=compact_keys)
    key = _cache_key(offsets, columns, shape, options)
    directory = Path(cache_dir)
    path = directory / (key + ".npz")
    try:
        return _read_plan(path, key)
    except (OSError, ValueError, EOFError, KeyError, BadZipFile):
        pass
    plan = make_attention_window_plan(offsets, columns, shape, **options)
    directory.mkdir(parents=True, exist_ok=True)
    _write_plan(path, key, plan)
    return plan
