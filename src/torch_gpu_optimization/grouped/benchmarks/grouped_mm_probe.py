"""Profile the installed PyTorch grouped_mm implementation on the local GPU."""

import torch
from torch.nn.functional import grouped_mm


def main():
    print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    torch.manual_seed(0)
    a = torch.randn(128, 64, device="cuda", dtype=torch.float16)
    weights = torch.randn(2, 64, 64, device="cuda", dtype=torch.float16).transpose(-1, -2)
    offsets = torch.tensor([16, 128], device="cuda", dtype=torch.int32)
    reference = torch.cat((a[:16] @ weights[0], a[16:] @ weights[1]))
    torch.testing.assert_close(grouped_mm(a, weights, offs=offsets), reference)
    torch.cuda.synchronize()

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        grouped_mm(a, weights, offs=offsets)
        torch.cuda.synchronize()
    for event in profile.events():
        if any(word in event.name.lower() for word in ("grouped", "memcpy", "gemm")):
            print(event.name)

    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = grouped_mm(a, weights, offs=offsets)
    except RuntimeError as error:
        print("Capture failed:", str(error).splitlines()[0])
    else:
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, reference)
        print("Capture and replay passed")


if __name__ == "__main__":
    main()
