"""Check independent projection math, row layout and CUDA Graph replay."""

from itertools import product

import torch

from torch_gpu_optimization.sparse.sddmm.sparse_qk_projection import bind_project_qk, prepare_qk_projection, project_qk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def check_outputs(views, inputs, weights):
    for actual, weight in zip(views, weights):
        torch.testing.assert_close(actual, inputs @ weight, atol=0, rtol=0)


@torch.inference_mode()
def main():
    for dtype, (width, alignment) in product(
        (torch.float16, torch.bfloat16), ((17, 1), (17, 16), (79, 32), (128, 16)),
    ):
        reduction = 65
        base = torch.arange(width * reduction, device="cuda", dtype=torch.int32).reshape(width, reduction)
        weights = (base.remainder(29).sub(14).to(dtype).T,
                   base.remainder(17).sub(18).to(dtype).T)
        projection = prepare_qk_projection(*weights, alignment=alignment)
        pitch = projection.block_width
        assert not projection.weight[:, width:pitch].count_nonzero()
        assert not projection.weight[:, pitch + width:].count_nonzero()
        x = torch.zeros((5, reduction), device="cuda", dtype=dtype)
        x[torch.arange(5), torch.tensor([0, 9, 18, 37, 64])] = 1
        backing = torch.full((7, 2 * pitch), -77.0, device="cuda", dtype=dtype)
        out = backing[1:-1]
        run, views = bind_project_qk(x, projection, out=out)
        assert views[0].storage_offset() == 2 * pitch
        assert views[1].storage_offset() == 3 * pitch
        assert all(view.stride() == (2 * pitch, 1) for view in views)
        check_outputs(run(), x, weights)
        check_outputs(project_qk(x, projection), x, weights)
        graph, _ = capture(run)
        x.copy_(-x.roll(1, dims=1))
        out.fill_(float("nan"))
        graph.replay()
        check_outputs(views, x, weights)
        assert (backing[0] == -77).all() and (backing[-1] == -77).all()

    x = torch.empty((5, 64), device="cuda", dtype=torch.float16)
    weight = torch.zeros((64, 32), device="cuda", dtype=x.dtype)
    projection = prepare_qk_projection(weight, weight)
    for invalid in (None, x, x.cpu(), torch.empty((64, 5), device="cuda", dtype=x.dtype).T):
        try:
            bind_project_qk(x, projection, out=invalid)
        except ValueError:
            continue
        raise AssertionError("An incompatible Q/K output buffer was accepted")
    print("8 independent projection and CUDA Graph cases passed, plus 4 output validation checks")


if __name__ == "__main__":
    main()
