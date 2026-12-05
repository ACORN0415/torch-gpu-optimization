"""Run each capture probe in its own CUDA context."""
import sys

import torch
from torch_gpu_optimization.probes.histogram_probe import fixed_histogram

def main():
    mode = sys.argv[1]
    x = torch.arange(4096, device="cuda", dtype=torch.int64) % 64
    expected = torch.bincount(x, minlength=64)
    if mode == "bincount":
        call = lambda: torch.bincount(x, minlength=64)
    elif mode == "histc":
        call = lambda: torch.histc(x, bins=64, min=0, max=64)
    elif mode == "triton":
        call = lambda: fixed_histogram(x, 64)
    else:
        raise ValueError(mode)

    for _ in range(3):
        assert torch.equal(call(), expected)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            output = call()
    except RuntimeError as error:
        message = str(error).splitlines()[0]
        if mode != "bincount" or "Cannot copy between CPU and CUDA tensors during CUDA graph capture" not in message:
            raise
        print(mode, "capture failed:", message)
    else:
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, expected)
        x.fill_(7)
        expected.zero_()
        expected[7] = x.numel()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, expected)
        print(mode, "capture and replay with changed input succeeded")


if __name__ == "__main__":
    main()
