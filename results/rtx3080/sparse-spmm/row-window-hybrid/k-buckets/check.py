import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_balance import make_spmm_work_order
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (bucket_spmm_tile_k, group_empty_spmm_rows, hybrid_spmm, make_spmm_tiles,
                                 pack_spmm_residual_rows, prepare_spmm_weights)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def fixture():
    m, n = 79, 640
    rows = []
    for row in range(m):
        group, lane = divmod(row, 16)
        if group < 3:
            width = (16, 32, 64)[group]
            col = ((torch.arange(3 * width // 4) + lane) % width).sort().values + group * 80
        elif group == 3:
            col = torch.arange(8) + 256 + lane * 8
        elif lane % 3:
            col = torch.arange(lane % 7) + 512
        else:
            col = torch.empty(0, dtype=torch.int64)
        rows.append(col.int())
    counts = torch.tensor(list(map(len, rows)), dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    return offsets, torch.cat(rows), (m, n)


@torch.inference_mode()
def main():
    torch.manual_seed(17)
    offsets, cols, shape = fixture()
    offsets_gpu, cols_gpu = offsets.cuda(), cols.cuda()
    checks = 0
    scheduled_checks = 0
    for clustered in (False, True):
        for compact in (False, True):
            for packed in (False, True):
                cpu = make_spmm_tiles(offsets, cols, minimum=0.125, cluster=clustered, compact=compact)
                cpu = pack_spmm_residual_rows(offsets, cpu) if packed else group_empty_spmm_rows(offsets, cpu)
                bucket = bucket_spmm_tile_k(cpu)
                fixed_tiles = cpu.tiles if packed else cpu
                small = bucket.tiles if packed else bucket
                if not clustered:
                    assert (small.count16, small.count32, len(small.tiles.bases)) == (1, 1, 3)
                kinds = ((16, small.count16), (32, small.count32),
                         (64, len(small.tiles.bases) - small.count16 - small.count32))
                lookup = {row.item(): i for i, row in enumerate(fixed_tiles.bases)}
                offset = slot = 0
                for k, count in kinds:
                    for i in range(count):
                        old = lookup[small.tiles.bases[offset + i].item()]
                        start = slot + i * k
                        torch.testing.assert_close(small.tiles.neighbors[start:start+k], fixed_tiles.neighbors[old, :k])
                        torch.testing.assert_close(small.tiles.mapping[start*16:(start+k)*16].reshape(16, k),
                                                   fixed_tiles.mapping[old, :, :k])
                    slot += k * count
                    offset += count
                gpu = bucket.to("cuda")
                orders = []
                for strategy in ("heavy-first", "interleave"):
                    order = make_spmm_work_order(offsets, bucket, strategy=strategy)
                    torch.testing.assert_close(order.sort().values, torch.arange(len(order), dtype=torch.int32))
                    orders.append(order.cuda())
                for dtype in (torch.float16, torch.bfloat16):
                    values = torch.rand(len(cols), device="cuda", dtype=dtype) - 0.5
                    dense = torch.full((shape[1], 96), float("nan"), device="cuda", dtype=dtype)[:, :71].normal_()
                    bias = torch.randn(dense.shape[1], device="cuda")

                    def expected(use_epilogue, output_dtype):
                        matrix = torch.sparse_csr_tensor(offsets_gpu, cols_gpu, values.double(), size=shape,
                                                         check_invariants=True)
                        result = (matrix @ dense.double()).float()
                        if use_epilogue:
                            result = (result + bias).relu()
                        return result.to(output_dtype)

                    def check(actual, target):
                        atol, rtol = (5e-5, 4e-5) if target.dtype == torch.float32 else (3e-5, 8e-3)
                        torch.testing.assert_close(actual, target, atol=atol, rtol=rtol)

                    for prepared in (False, True):
                        plan = prepare_spmm_weights(offsets_gpu, values, gpu) if prepared else gpu
                        for rw, output_dtype in ((None, torch.float32), (2, torch.bfloat16)):
                            out = torch.full((shape[0], 80), float("nan"), device="cuda",
                                             dtype=output_dtype)[:, :dense.shape[1]]

                            def run():
                                return hybrid_spmm(offsets_gpu, cols_gpu, values, dense, plan, residual_warps=rw,
                                                   block_n=64, small_tail=True, output_alignment=16, out=out,
                                                   bias=bias if rw is not None else None, relu=rw is not None,
                                                   output_dtype=output_dtype)

                            result = run()
                            assert result is out
                            check(result, expected(rw is not None, output_dtype))
                            if rw is None:
                                normal = result.clone()
                                for order in orders:
                                    out.fill_(float("nan"))
                                    actual = hybrid_spmm(offsets_gpu, cols_gpu, values, dense, plan,
                                                         work_order=order, block_n=64, small_tail=True,
                                                         output_alignment=16, out=out)
                                    torch.testing.assert_close(actual, normal, atol=0, rtol=0)
                                    scheduled_checks += 1
                            if not clustered and compact and packed:
                                graph, result = capture(run)
                                dense.neg_()
                                out.fill_(float("nan"))
                                graph.replay()
                                check(result, expected(rw is not None, output_dtype))
                                dense.neg_()
                            checks += 1

    empty_offsets = torch.zeros(8, dtype=torch.int32)
    empty_plan = bucket_spmm_tile_k(make_spmm_tiles(empty_offsets, cols[:0])).to("cuda")
    result = hybrid_spmm(empty_offsets.cuda(), cols_gpu[:0], values[:0], dense, empty_plan)
    torch.testing.assert_close(result, torch.zeros_like(result), atol=0, rtol=0)
    print(f"{checks} FP16/BF16 GPU checks passed for bucketed maps, prepared values, packed residuals and both launch modes.")
    print(f"{scheduled_checks} GPU comparisons matched unscheduled output exactly for the two work orders.")
    print("CPU tile reconstruction, strided inputs/outputs, epilogue, changed-input replay and empty plans passed.")


if __name__ == "__main__":
    main()
