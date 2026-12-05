"""Compare independent QK feature tiles for short rows in online CSR attention."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_long_row_bench import (
    feed, long_row_fixture,
)
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrices', nargs='*', type=Path, default=[])
    parser.add_argument('--sizes', type=int, nargs='*', default=[])
    parser.add_argument('--widths', type=int, nargs='+', default=[33, 79])
    parser.add_argument('--seeds', type=int, nargs='+', default=[57, 83])
    parser.add_argument('--dispatch', choices=('split', 'mixed', 'both'), default='both')
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument('--out', type=Path)
    out.add_argument('--profile', choices=('shared-16', 'short-32', 'short-64'))
    args = parser.parse_args()
    if not args.sizes and not args.matrices:
        parser.error('Choose at least one matrix or synthetic fixture')
    if any(size < 513 for size in args.sizes) or any(not 1 <= width <= 128 for width in args.widths):
        parser.error('Expected synthetic sizes at least 513 and QK widths between 1 and 128')
    torch.set_num_threads(2)
    fixtures = [(f'synthetic-{size}-513', long_row_fixture(size, 513)) for size in args.sizes]
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        fixtures.append((path.name, (offsets, cols, shape)))
    modes = {'shared-16': None, 'short-32': 32, 'short-64': 64}
    dispatches = (False, True) if args.dispatch == 'both' else (args.dispatch == 'mixed',)
    settings = list(product(args.widths, args.seeds, dispatches))
    if args.profile and (len(settings) != 1 or len(fixtures) != 1):
        parser.error('Profile requires one condition')
    records = []
    for name, (offsets, cols, shape) in fixtures:
        plan = make_attention_window_plan(offsets, cols, shape, minimum=128, key_tile=128,
                                          adaptive_keys=True, compact_keys=True).to('cuda')
        longest = offsets.diff().topk(min(8, shape[0])).indices
        residual = plan.offsets.diff()
        same_math = (residual == 0) | (residual > 32)
        for width, seed, mixed in settings:
            q, k, v = feed(plan, width, 32, seed, True)
            selected, lengths, columns = choose_rows(offsets, cols, seed, required_rows=longest)

            def oracle():
                return reference(q[selected], k, v, lengths, columns)[1]

            expected = oracle()
            graphs, outputs = {}, {}
            for mode, tile in modes.items():
                if args.profile and args.profile != mode:
                    continue
                run = partial(sampled_csr_attention_hybrid, q, k, v, plan, single_launch=mixed,
                              remainder_schedule='online', short_qk_tile=tile)
                torch.testing.assert_close(run()[selected], expected, atol=4e-5, rtol=5e-5)
                graphs[mode], outputs[mode] = capture(partial(repeat, run, 32))
            if args.profile:
                profile_graph(graphs[args.profile])
                return
            q.neg_()
            v.mul_(0.5)
            expected = oracle()
            for tile, graph in graphs.items():
                outputs[tile].fill_(float('nan'))
                graph.replay()
                assert torch.isfinite(outputs[tile]).all().item()
                torch.testing.assert_close(outputs[tile][selected], expected, atol=4e-5, rtol=5e-5)
            expected_unchanged = outputs['shared-16'][same_math].view(torch.int32)
            for output in outputs.values():
                torch.testing.assert_close(output[same_math].view(torch.int32), expected_unchanged, atol=0, rtol=0)
            sample_order = list(graphs)
            rng = random.Random(seed)
            measurements = {tile: [] for tile in sample_order}
            for _ in range(9):
                rng.shuffle(sample_order)
                for tile in sample_order:
                    measurements[tile].append(timed_replay(graphs[tile], 32))
            for mode, times in measurements.items():
                records.append(dict(matrix=name, width=width, seed=seed, mixed=mixed, mode=mode,
                                    window_count=plan.starts.numel(), max_degree=plan.buckets.max_degree,
                                    graph_us=median(times), samples_us=' '.join(f'{time:.5f}' for time in times)))
            print(name, width, seed, mixed, plan.starts.numel(),
                  {tile: round(median(times), 3) for tile, times in measurements.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    main()
