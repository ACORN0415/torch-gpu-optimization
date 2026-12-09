"""Compare CTA ordering on an identical mixed CSR attention grid."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_long_row_bench import feed
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import (
    choose_rows, mixed_fixture,
)
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench import peak_bytes
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


ORDERS = {
    'identity': (None, 'front'),
    'heavy-128': (128, 'front'),
    'heavy-256': (256, 'front'),
    'after-windows-256': (256, 'after-windows'),
    'interleave-256': (256, 'interleave'),
}


def fixture(size, long_rows, degrees):
    offsets, columns, shape = mixed_fixture(size)
    rows = list(columns.split(offsets.diff().tolist()))
    eligible = [row for row in range(size) if row // 16 % 2]
    positions = [(i * len(eligible)) // long_rows for i in range(long_rows)]
    column_patterns = [torch.arange(degree, dtype=torch.int32) for degree in degrees]
    for index, position in enumerate(positions):
        row = eligible[position]
        long_columns = column_patterns[index % len(column_patterns)]
        rows[row] = ((long_columns + row * 13) % size).sort().values
    lengths = [row.numel() for row in rows]
    return torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32), torch.cat(rows), shape


def benchmark(plan, sample, width, value_width, seed, warp_counts, schedule, args):
    selected, lengths, cols = sample
    q, k, v = feed(plan, width, value_width, seed, args.pitched)
    if args.data == 'equal':
        q.fill_(0.25)
        k.fill_(0.25)
    elif args.data == 'zero':
        q.zero_()
        k.zero_()
        v.zero_()
    elif args.data == 'peaked':
        q.mul_(3)
        k.mul_(3)

    identity = partial(sampled_csr_attention_hybrid, q, k, v, plan, single_launch=True,
                       remainder_schedule=schedule,
                       qk_tile=args.qk_tile)
    tiles = args.paired_short_qk_tiles or (args.short_qk_tile,)
    launches = list(product(warp_counts, tiles))
    labels = [args.profile] if args.profile else args.modes
    oracle = reference(q[selected], k, v, lengths, cols)[1]
    graphs, outputs, peaks = {}, {}, {}
    for warps, tile in launches:
        expected = identity(remainder_warps=warps, short_qk_tile=tile)
        assert torch.isfinite(expected).all().item()
        torch.testing.assert_close(expected[selected], oracle, atol=4e-5, rtol=5e-5)
        for label in labels:
            cutoff, placement = ORDERS[label]
            run = partial(identity, remainder_warps=warps, short_qk_tile=tile,
                          heavy_first_degree=cutoff, heavy_placement=placement)
            torch.testing.assert_close(run().view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
            key = (warps, tile, label)
            peaks[key] = peak_bytes(run)
            graphs[key], outputs[key] = capture(partial(repeat, run, 32))
    if args.profile:
        profile_graph(graphs[warp_counts[0], tiles[0], args.profile])
        return

    q.neg_()
    v.mul_(0.5)
    oracle = reference(q[selected], k, v, lengths, cols)[1]
    for warps, tile in launches:
        expected = identity(remainder_warps=warps, short_qk_tile=tile)
        assert torch.isfinite(expected).all().item()
        torch.testing.assert_close(expected[selected], oracle, atol=4e-5, rtol=5e-5)
        for label in labels:
            key = (warps, tile, label)
            outputs[key].fill_(float('nan'))
            graphs[key].replay()
            torch.testing.assert_close(outputs[key].view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
    names = list(graphs)
    rng = random.Random(seed)
    timings = {name: [] for name in names}
    for _ in range(11):
        rng.shuffle(names)
        for name in names:
            timings[name].append(timed_replay(graphs[name], 32))
    for (warps, tile, label), values in timings.items():
        yield dict(width=width, value_width=value_width, warps=warps, seed=seed, schedule=schedule,
                   data=args.data, pitched=args.pitched, qk_tile=args.qk_tile, short_qk_tile=tile,
                   window_count=plan.starts.numel(),
                   window_edges=plan.covered_edges, max_remainder_degree=plan.buckets.max_degree,
                   remainder_edges=plan.remaining.numel(), empty_rows=plan.empty_rows.numel(),
                   bands=' '.join(f'{tile}:{count}' for tile, _, count in plan.buckets.bands),
                   mode=label, peak_bytes=peaks[warps, tile, label], graph_us=median(values),
                   samples_us=' '.join(f'{time:.5f}' for time in values))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrices', type=Path, nargs='*', default=[])
    parser.add_argument('--synthetic', type=int, nargs='*', default=[])
    parser.add_argument('--long-rows', type=int, nargs='+', default=[0, 16, 64])
    parser.add_argument('--degrees', type=int, nargs='+', default=[96, 257, 513])
    parser.add_argument('--mix-degrees', action='store_true',
                        help='Use all requested degrees in the same synthetic mask')
    parser.add_argument('--widths', type=int, nargs='+', default=[17, 33])
    parser.add_argument('--value-widths', type=int, nargs='+', default=[32])
    parser.add_argument('--warps', choices=('2', '4', 'auto'), nargs='+', default=['2', '4'])
    parser.add_argument('--paired-warps', action='store_true',
                        help='Compare the requested warp counts in the same shuffled timing rounds')
    parser.add_argument('--seeds', type=int, nargs='+', default=[57, 83])
    parser.add_argument('--schedules', choices=('auto', 'whole', 'online'), nargs='+', default=['online'])
    parser.add_argument('--data', choices=('random', 'equal', 'zero', 'peaked'), default='random')
    parser.add_argument('--pitched', action='store_true')
    parser.add_argument('--qk-tile', type=int, choices=(16, 32, 64), default=32)
    short_tiles = parser.add_mutually_exclusive_group()
    short_tiles.add_argument('--short-qk-tile', type=int, choices=(16, 32, 64),
                             help='QK tile for non-streaming SIMT rows when online attention is active')
    short_tiles.add_argument('--paired-short-qk-tiles', type=int, choices=(16, 32, 64), nargs='+',
                             help='Compare tiles and placements in the same shuffled timing rounds')
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument('--out', type=Path)
    dest.add_argument('--profile', choices=tuple(ORDERS))
    parser.add_argument('--modes', choices=tuple(ORDERS), nargs='+',
                        default=['identity', 'heavy-128', 'heavy-256'])
    args = parser.parse_args()
    if args.paired_short_qk_tiles and (args.profile or len(set(args.paired_short_qk_tiles))
                                       != len(args.paired_short_qk_tiles)):
        parser.error('Paired short-row QK tiles must be distinct and require --out')
    if args.paired_warps and (args.profile or len(set(args.warps)) != len(args.warps)):
        parser.error('Paired warp counts must be distinct and require --out')
    args.warps = [int(warps) if warps != 'auto' else warps for warps in args.warps]
    if not args.matrices and not args.synthetic:
        parser.error('Choose at least one matrix or synthetic fixture')
    if any(not 1 <= width <= 128 for width in (*args.widths, *args.value_widths)):
        parser.error('Expected widths between 1 and 128')
    if args.synthetic:
        size = min(args.synthetic)
        eligible = (size // 32) * 16 + max(size % 32 - 16, 0)
        if (size < 128 or min(args.long_rows) < 0 or max(args.long_rows) > eligible
                or min(args.degrees) < 1 or max(args.degrees) > min(size, 1024)):
            parser.error('The synthetic dimensions must cover each long-row count and degree (up to 1024)')
    fixtures = [(path.name, load_matrix(path)) for path in args.matrices]
    fixtures = [(name, (offsets, cols, shape)) for name, (offsets, cols, _, shape) in fixtures]
    degrees = [tuple(args.degrees)] if args.mix_degrees else [(degree,) for degree in args.degrees]
    for size, count, degree_group in product(args.synthetic, args.long_rows, degrees):
        if count == 0 and degree_group != degrees[0]:
            continue
        label = '+'.join(map(str, degree_group))
        fixtures.append((f'synthetic-{size}-long-{count}-degree-{label}', fixture(size, count, degree_group)))
    warp_groups = (tuple(args.warps),) if args.paired_warps else [(warps,) for warps in args.warps]
    settings = list(product(args.widths, args.value_widths, args.seeds, warp_groups, args.schedules))
    if args.profile and (len(fixtures) != 1 or len(settings) != 1):
        parser.error('Profiling requires one fixture and one combination of widths, seed, warps and schedule')
    torch.set_num_threads(2)
    records = []
    for name, (offsets, columns, shape) in fixtures:
        plan = make_attention_window_plan(offsets, columns, shape, minimum=128, key_tile=128,
                                          adaptive_keys=True, compact_keys=True).to('cuda')
        required = offsets.diff().topk(min(shape[0], 8)).indices
        samples = {seed: choose_rows(offsets, columns, seed, required_rows=required) for seed in args.seeds}
        for width, value_width, seed, warp_counts, schedule in settings:
            rows = list(benchmark(plan, samples[seed], width, value_width, seed, warp_counts, schedule, args))
            records.extend(dict(matrix=name, **row) for row in rows)
            if rows:
                print(name, width, value_width, seed, warp_counts, schedule,
                      {(row['warps'], row['short_qk_tile'], row['mode']): round(row['graph_us'], 3)
                       for row in rows}, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    main()
