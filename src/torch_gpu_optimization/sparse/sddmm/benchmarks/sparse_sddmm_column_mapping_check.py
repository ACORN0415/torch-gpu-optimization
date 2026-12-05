"""Check column-bitmap scatter on grouped, pitched and boundary tile plans."""

from itertools import product

import torch

from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench import make_mask
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_column_mapping import decode_column_bitmap, encode_column_bitmap
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    compact_column_bitmap_mapping, make_column_groups, make_hybrid_plan, make_row_pairs, sampled_dot_hybrid,
)


@torch.inference_mode()
def main():
    dense_offsets = torch.arange(0, 257, 16, dtype=torch.int32)
    dense_cols = torch.arange(16, dtype=torch.int32).repeat(16)
    dense = make_hybrid_plan(dense_offsets, dense_cols, (16, 16), column_bitmap=True)
    assert dense.mapping.shape == (1, 16) and dense.mapping.dtype == torch.int32
    sparse = make_hybrid_plan(torch.arange(17, dtype=torch.int32), dense_cols[:16],
                              (16, 16), column_bitmap=True)
    assert not sparse.blocks.numel() and sparse.map_offsets is None

    generator = torch.Generator(device="cuda").manual_seed(17)
    size = 131
    offsets, cols = make_mask(size, "partial-tiles", 9)
    order = torch.arange(size - 1, -1, -1, dtype=torch.int32)
    for options, minimum, bucket_tiles in product(
        ({}, {"row_order": order, "col_order": order}, {"row_order": order, "panel_columns": True}),
        (1, 128, 256),
        (False, True),
    ):
        make = dict(minimum=minimum, bucket_tiles=bucket_tiles, **options)
        explicit = make_hybrid_plan(offsets, cols, (size, size), **make)
        old = compact_column_bitmap_mapping(explicit)
        new = make_hybrid_plan(offsets, cols, (size, size), column_bitmap=True, **make)
        for tensor, previous in zip(new[2:], old[2:]):
            torch.testing.assert_close(tensor, previous, rtol=0, atol=0)

    tested = 0
    for permutation in ({}, {"row_order": order, "col_order": order}):
        explicit = make_hybrid_plan(offsets, cols, (size, size), **permutation)
        count = explicit.nnz - explicit.tail_cols.numel()
        encoded = encode_column_bitmap(explicit.mapping, expected_valid=count, nnz=explicit.nnz)
        torch.testing.assert_close(decode_column_bitmap(encoded, expected_valid=count, nnz=explicit.nnz),
                                   explicit.mapping)
        selected = make_hybrid_plan(offsets, cols, (size, size), column_bitmap=True, **permutation)
        assert selected.nbytes <= explicit.nbytes
        bitmap = selected if selected.mapping.dtype == torch.int64 else explicit._replace(
            mapping=encoded.headers, map_offsets=encoded.destinations,
        )
        bitmap = bitmap.to("cuda")
        pairs = make_row_pairs(explicit, max_tiles=4).cuda()
        keys = make_column_groups(explicit, max_tiles=4).to("cuda")
        explicit = explicit.to("cuda")
        for dtype, width in product((torch.float16, torch.bfloat16), (17, 79, 128)):
            a, b = (torch.randn(size, ((width + 7) // 8 + extra) * 8, device="cuda", dtype=dtype,
                                generator=generator)[:, :width] for extra in (0, 1))
            for options, fused in product(({}, {"pairs": pairs}, {"key_groups": keys},
                                           {"key_groups": keys, "key_row_major": True}), (False, True)):
                expected = sampled_dot_hybrid(a, b, explicit, fuse_tile_tail=fused, **options)
                actual = sampled_dot_hybrid(a, b, bitmap, fuse_tile_tail=fused, **options)
                torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
                tested += 1
    print(f"{tested} CUDA bitwise comparisons and 18 CPU plan equivalence cases passed, plus affine and all-tail selection")


if __name__ == "__main__":
    main()
