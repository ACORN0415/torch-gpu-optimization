import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _encode_row_tiles
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def check_encoder():
    for span, dtype in ((255, torch.uint8), (256, torch.uint16),
                        (65535, torch.uint16), (65536, torch.int32)):
        full = [170, 100 + span, 100, 110, 100, 109, 107, 105]
        original = torch.tensor(full + [100 + span, 101 + span], dtype=torch.int32)
        for ordered in (False, True):
            rows = original.sort().values if ordered else original.clone()
            expected = rows.clone()
            encoded, bases = _encode_row_tiles(rows, 8, ordered=ordered)
            assert encoded.dtype == dtype
            if bases is None:
                assert dtype == torch.int32
                torch.testing.assert_close(encoded, expected, atol=0, rtol=0)
            else:
                torch.testing.assert_close(encoded.int() + bases.repeat_interleave(8)[:len(rows)],
                                           expected, atol=0, rtol=0)
    print("CPU: ordered and unordered spans 255/256/65535/65536, including a partial final program")


def pattern(m, row_to_cols):
    counts = torch.zeros(m, dtype=torch.int32)
    counts[list(row_to_cols)] = torch.tensor([len(cols) for cols in row_to_cols.values()], dtype=torch.int32)
    offsets = torch.cat((counts[:1] * 0, counts.cumsum(0, dtype=torch.int32)))
    cols = torch.tensor([col for row in sorted(row_to_cols) for col in row_to_cols[row]], dtype=torch.int32)
    return offsets, cols


@torch.inference_mode()
def main():
    torch.manual_seed(18)
    check_encoder()
    mixed_rows = {r: sorted({*range(0, 64, 4), 65 + r}) for r in range(16)}
    mixed_rows.update({r: list(range(r - 16, r - 13)) for r in range(16, 21)})
    dense_rows = {r: list(range(16)) for r in range(16)}
    cases = (
        ("mixed", 37, 97, mixed_rows, 20, torch.uint8, torch.uint8),
        ("all-tail-uint16", 257, 65536, {0: [0, 255], 256: [256, 65535]}, 256, torch.uint16, torch.uint16),
        ("all-tail-wide-columns", 257, 65537, {0: [0, 255], 256: [256, 65536]}, 256, torch.uint16, torch.int32),
        ("all-tail-wide-rows", 65537, 257, {0: [0, 255], 65536: [255, 256]}, 256, torch.int32, torch.uint16),
        ("single-edge", 1, 65537, {0: [65536]}, 256, torch.int32, torch.int32),
        ("all-dense", 16, 16, dense_rows, 256, torch.int32, torch.int32),
        ("empty", 17, 17, {}, 256, torch.int32, torch.int32),
    )
    for label, m, n, rows, minimum, row_dtype, col_dtype in cases:
        offsets, cols = pattern(m, rows)
        original_rows = torch.arange(m).repeat_interleave(offsets.diff()).cuda()
        original_cols = cols.cuda()
        for order in ("tile", "csr"):
            kwargs = dict(minimum=minimum, tail_order=order, panel_columns=True, compact_mapping=True)
            raw = make_hybrid_plan(offsets, cols, (m, n), **kwargs)
            packed = make_hybrid_plan(offsets, cols, (m, n), **kwargs, compact_tail=True)
            assert packed.tail_rows.dtype == row_dtype and packed.tail_cols.dtype == col_dtype
            assert (packed.tail_row_bases is None) == (row_dtype == torch.int32)
            assert packed.nbytes <= raw.nbytes
            assert bool(len(packed.blocks)) == (label in ("mixed", "all-dense"))
            assert bool(len(packed.tail_rows)) == (label not in ("all-dense", "empty"))
            raw, packed = raw.to("cuda"), packed.to("cuda")
            for dtype in (torch.float16, torch.bfloat16):
                a, b = (torch.randn((size, 17), device="cuda", dtype=dtype) for size in (m, n))

                def run():
                    return sampled_dot_hybrid(a, b, packed)

                actual = run()
                baseline = sampled_dot_hybrid(a, b, raw)
                torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
                if len(cols):
                    expected = reference(a, b, original_rows, original_cols)
                    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)
                    graph, out = capture(run)
                    a.neg_()
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(out, -baseline, atol=0, rtol=0)
        print(label, "FP16/BF16, tile/CSR order, matches raw indices exactly")


if __name__ == "__main__":
    main()
