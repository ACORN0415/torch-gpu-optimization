"""Compare PyTorch bincount with fixed-size GPU histograms on valid labels."""
import csv
from functools import partial
from statistics import median
from time import perf_counter

import torch
import triton
import triton.language as tl


@triton.jit
def tile_histogram(labels, output, n, stride,
                   bins: tl.constexpr, block: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    index = tile * block + tl.arange(0, block)
    value = tl.load(labels + index * stride, index < n, other=0)
    valid = (index < n) & (value >= 0) & (value < bins)
    count = tl.histogram(tl.where(valid, value, 0).to(tl.int32), bins, mask=valid)
    tl.store(output + tile * bins + tl.arange(0, bins), count)


def fixed_histogram(labels, bins):
    """Count CUDA int64 labels into power-of-two bins. Ignore invalid labels."""
    if labels.ndim != 1 or labels.dtype != torch.int64 or not labels.is_cuda:
        raise ValueError("Expected a 1-D CUDA int64 tensor")
    if bins < 2 or bins > 1024 or bins & (bins - 1):
        raise ValueError("Expected a power-of-two bin count in [2, 1024]")
    if not labels.numel():
        return torch.zeros(bins, dtype=torch.int64, device=labels.device)
    block = 2048
    tiles = triton.cdiv(labels.numel(), block)
    local = torch.empty((tiles, bins), dtype=torch.int32, device=labels.device)
    with torch.cuda.device(labels.device):
        tile_histogram[(tiles,)](labels, local, labels.numel(), labels.stride(0), bins, block)
    return local.sum(0, dtype=torch.int64)


def fixed_scatter(labels, bins):
    result = torch.zeros(bins, device=labels.device, dtype=torch.int64)
    return result.scatter_add_(0, labels, torch.ones_like(labels))


def compare():
    assert torch.cuda.is_available()
    gpu = torch.device("cuda", torch.cuda.current_device())
    print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name(gpu), flush=True)
    generator = torch.Generator(device=gpu).manual_seed(20261204)
    for bin_count in (64, 1024):
        edge = torch.tensor([-9, 0, 1, bin_count - 1, bin_count, 1 << 40], device=gpu)
        valid = edge[(edge >= 0) & (edge < bin_count)]
        assert torch.equal(fixed_histogram(edge, bin_count), torch.bincount(valid, minlength=bin_count))
        assert torch.equal(fixed_histogram(edge[0:0], bin_count), torch.bincount(valid[0:0], minlength=bin_count))
        assert torch.equal(fixed_histogram(edge[::2], bin_count),
                           torch.bincount(edge[::2][(edge[::2] >= 0) & (edge[::2] < bin_count)], minlength=bin_count))
    rows = []
    for n in (4096, 262144, 4194304):
        for bins in (64, 1024):
            for distribution in ("uniform", "90% zero contiguous", "90% zero shuffled"):
                labels = torch.randint(bins, (n,), device=gpu, generator=generator)
                if distribution != "uniform":
                    labels[:9 * n // 10] = 0
                if distribution == "90% zero shuffled":
                    labels = labels[torch.randperm(n, device=gpu, generator=generator)]
                expected = torch.bincount(labels, minlength=bins)
                iterations = 10 if n < 4194304 else 6
                methods = {
                    "torch.bincount": partial(torch.bincount, labels, minlength=bins),
                    "scatter_add": partial(fixed_scatter, labels, bins),
                    "torch.histc fixed": partial(torch.histc, labels, bins=bins, min=0, max=bins),
                    "Triton fixed histogram": partial(fixed_histogram, labels, bins),
                }
                timings = {name: [] for name in methods}
                for name, fn in methods.items():
                    for _ in range(3):
                        actual = fn()
                    assert torch.equal(actual, expected), (n, bins, distribution, name)
                for repeat in range(5):
                    order = list(methods)
                    offset = repeat % len(order)
                    for name in order[offset:] + order[:offset]:
                        fn = methods[name]
                        torch.cuda.synchronize()
                        start = perf_counter()
                        for _ in range(iterations):
                            result = fn()
                        torch.cuda.synchronize()
                        microseconds = (perf_counter() - start) * 1e6 / iterations
                        timings[name].append(microseconds)
                        rows.append(dict(n=n, bins=bins, distribution=distribution, method=name, repeat=repeat,
                                         per_call_us=microseconds))
                print(n, bins, distribution,
                      " ".join(f"{key}={median(v):.1f}us" for key, v in timings.items()), flush=True)
    with open("histogram.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    compare()
