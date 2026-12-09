"""Interleave packed QKV row and block layouts on identical masks."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import (
    choose_rows, mixed_fixture,
)
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


LAYOUTS = ((1, 1), (1, 8), (8, 8), (16, 16), (32, 32))


def round_up(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def bind(source, weights, block_alignment, row_alignment, *, value_alignment=None, minimum_pitch=0):
    starts, end = [], 0
    for index, weight in enumerate(weights):
        alignment = value_alignment if index == 2 and value_alignment is not None else block_alignment
        start = round_up(end, alignment)
        starts.append(start)
        end = start + weight.shape[1]
    pitch = round_up(max(end, minimum_pitch), row_alignment)
    packed = source.new_zeros((source.shape[1], pitch))
    out = source.new_empty((source.shape[0], pitch))
    views = tuple(out[:, start:start + weight.shape[1]] for start, weight in zip(starts, weights))
    for start, weight in zip(starts, weights):
        packed[:, start:start + weight.shape[1]].copy_(weight)

    def project():
        torch.mm(source, packed, out=out)
        return views

    return project, out, starts


def measure(plan, sample, width, value_width, seed, reduction, profile=None):
    generator = torch.Generator(device='cuda').manual_seed(seed)
    source = torch.randn((plan.shape[0], reduction), generator=generator, device='cuda', dtype=torch.bfloat16)
    weights = tuple(torch.randn((reduction, columns), generator=generator, device='cuda', dtype=torch.bfloat16)
                    * reduction ** -0.5 for columns in (width, width, value_width))
    selected, degrees, cols = sample
    routes, data = {}, {}

    def independent_attention():
        q, k, v = ((source.double() @ weight.double()).bfloat16() for weight in weights)
        return reference(q[selected], k, v, degrees, cols)[1]

    independent = independent_attention()
    for block, row in LAYOUTS:
        if profile is not None and (block, row) != profile:
            continue
        project, buffer, starts = bind(source, weights, block, row)

        def run(project=project):
            q, k, v = project()
            return sampled_csr_attention_hybrid(q, k, v, plan, single_launch=True)

        q, k, v = project()
        exact = reference(q[selected], k, v, degrees, cols)[1]
        actual = run()[selected]
        torch.testing.assert_close(actual, exact, atol=1e-4, rtol=5e-5)
        torch.testing.assert_close(exact, independent, atol=0.005, rtol=0.01)
        project_graph, _ = capture(partial(repeat, project, 32))
        graph, out = capture(partial(repeat, run, 32))
        if profile is not None:
            profile_graph(graph)
            return ()
        name = (block, row)
        routes[name] = (graph, project_graph, out, buffer, project)
        data[name] = dict(width=width, value_width=value_width, seed=seed, reduction=reduction,
                          block_alignment=block, row_alignment=row, pitch=buffer.shape[1],
                          key_offset=starts[1], value_offset=starts[2], projection_bytes=buffer.nbytes,
                          packed_weight_bytes=reduction * buffer.shape[1] * source.element_size(),
                          window_edges=plan.covered_edges, rows=plan.shape[0],
                          reduced_precision=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                          projection_induced_output_max_abs=(exact - independent).abs().max().item(),
                          output_max_abs_vs_fp64_projection=(actual - independent).abs().max().item())

    source.mul_(-0.5)
    independent = independent_attention()
    for name, (graph, _, out, buffer, project) in routes.items():
        q, k, v = project()
        exact = reference(q[selected], k, v, degrees, cols)[1]
        buffer.fill_(float('nan'))
        out.fill_(float('nan'))
        graph.replay()
        assert torch.isfinite(out).all().item()
        torch.testing.assert_close(out[selected], exact, atol=1e-4, rtol=5e-5)
        torch.testing.assert_close(exact, independent, atol=0.005, rtol=0.01)
        data[name]['replay_output_max_abs_vs_fp64_projection'] = (out[selected] - independent).abs().max().item()

    order = list(routes)
    rng = random.Random(seed)
    clocks = ('pipeline', 'projection')
    for index, clock in enumerate(clocks):
        samples = {name: [] for name in order}
        for _ in range(11):
            rng.shuffle(order)
            for name in order:
                samples[name].append(timed_replay(routes[name][index], 32))
        for name, timings in samples.items():
            data[name][f'{clock}_us'] = median(timings)
            data[name][f'{clock}_rounds_us'] = ' '.join(f'{t:.5f}' for t in timings)
    return data.values()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrices', nargs='*', type=Path, default=[])
    parser.add_argument('--sizes', nargs='*', type=int, default=[512, 2048])
    parser.add_argument('--widths', nargs='+', type=int, default=[33, 79])
    parser.add_argument('--value-widths', nargs='+', type=int, default=[19, 65])
    parser.add_argument('--seeds', nargs='+', type=int, default=[57, 83])
    parser.add_argument('--reduction', type=int, default=192)
    parser.add_argument('--allow-reduced-precision', action='store_true')
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--out', type=Path)
    destination.add_argument('--profile', choices=tuple(f'{block}:{row}' for block, row in LAYOUTS))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = args.allow_reduced_precision
    torch.set_num_threads(2)
    if not args.sizes and not args.matrices:
        parser.error('Choose at least one matrix or synthetic fixture')
    if any(size < 128 for size in args.sizes):
        parser.error('Expected synthetic sizes of at least 128')
    if any(not 1 <= width <= 128 for width in (*args.widths, *args.value_widths)) or args.reduction < 1:
        parser.error('Expected feature widths in [1, 128] and positive reduction size')
    fixtures = [(f'synthetic-{size}', mixed_fixture(size)) for size in args.sizes]
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        if shape[0] != shape[1] or not cols.numel():
            parser.error('Shared projection input requires a nonempty square CSR mask')
        fixtures.append((path.name, (offsets, cols, shape)))
    if args.profile is not None:
        if len(fixtures) != 1 or any(len(x) != 1 for x in (args.widths, args.value_widths, args.seeds)):
            parser.error('Profiling requires one fixture, QK width, value width and seed')
        _, (offsets, cols, shape) = fixtures[0]
        plan = make_attention_window_plan(offsets, cols, shape, minimum=96,
                                          adaptive_keys=True, compact_keys=True).to('cuda')
        sample = choose_rows(offsets, cols, args.seeds[0])
        measure(plan, sample, args.widths[0], args.value_widths[0], args.seeds[0], args.reduction,
                profile=tuple(map(int, args.profile.split(':'))))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as stream:
        writer = None
        for name, (offsets, cols, shape) in fixtures:
            plan = make_attention_window_plan(offsets, cols, shape, minimum=96,
                                              adaptive_keys=True, compact_keys=True).to('cuda')
            required = offsets.diff().topk(min(8, shape[0])).indices
            samples = {seed: choose_rows(offsets, cols, seed, required_rows=required) for seed in args.seeds}
            for width, value_width, seed in product(args.widths, args.value_widths, args.seeds):
                data = list(measure(plan, samples[seed], width, value_width, seed, args.reduction))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=['matrix', *data[0]], lineterminator='\n')
                    writer.writeheader()
                writer.writerows(dict(matrix=name, **row) for row in data)
                stream.flush()
                print(name, width, value_width, seed,
                      {(row['block_alignment'], row['row_alignment']): round(row['pipeline_us'], 3) for row in data},
                      flush=True)


if __name__ == '__main__':
    main()
