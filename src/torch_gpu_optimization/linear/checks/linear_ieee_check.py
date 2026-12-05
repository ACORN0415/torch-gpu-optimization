"""Check fixed-order IEEE linear, pitched inputs and live graph weights."""

from itertools import product

import torch

from torch_gpu_optimization.linear.linear_ieee import linear_ieee, pack_linear_ieee_weight, prepare_linear_ieee


def equal_bits(a, b):
    torch.testing.assert_close(a.view(torch.int32), b.view(torch.int32), atol=0, rtol=0)


def verify_shape(m, n, k, dtype, split_k):
    device = "cuda"
    a = torch.randn((m, k + 5), device=device).mul_(k**-0.5)[:, 2:k + 2]
    weight = torch.randn((n, k + 11), dtype=dtype, device=device)[:, 3:k + 3]
    reference = a.double() @ weight.double().T
    out = torch.empty((m, n), device=device)
    run = prepare_linear_ieee(a, weight, split_k=split_k, out=out)
    assert run() is out
    torch.testing.assert_close(out.double(), reference, atol=4e-5, rtol=3e-5)
    equal_bits(out, linear_ieee(a, weight.float(), split_k=split_k))
    equal_bits(out[:1], linear_ieee(a[:1], weight, split_k=split_k))
    packed = pack_linear_ieee_weight(weight)
    equal_bits(out, linear_ieee(a, packed, split_k=split_k))
    equal_bits(out, linear_ieee(a, pack_linear_ieee_weight(weight.float()), split_k=split_k))
    equal_bits(out[:1], linear_ieee(a[:1], packed, split_k=split_k))
    pitched = weight.new_empty((k, n + 3))[:, 1:n + 1].mT.copy_(weight)
    equal_bits(out, linear_ieee(a, pitched, split_k=split_k))

    torch.cuda.synchronize()
    packed_out = torch.empty_like(out)
    run_packed = prepare_linear_ieee(a, packed, split_k=split_k, out=packed_out)
    run_packed()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
        run_packed()
    weight.neg_()
    packed.neg_()
    packed_out.fill_(float("nan"))
    out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out.double(), -reference, atol=4e-5, rtol=3e-5)
    equal_bits(out, linear_ieee(a, weight.float(), split_k=split_k))
    equal_bits(out, packed_out)


def check_aligned_weights():
    device = "cuda"
    for dtype, k in product((torch.float16, torch.bfloat16), (1536, 2048, 2049, 2064)):
        m, n = 9, 4097
        a = torch.randn((m, k), device=device).mul_(k**-0.5)
        weight = torch.randn((n, k), dtype=dtype, device=device)
        aligned = pack_linear_ieee_weight(weight, align_columns=True)
        pitch = 4224
        assert aligned.shape == weight.shape
        assert aligned.stride() == (1, pitch)
        assert pack_linear_ieee_weight(aligned, align_columns=True) is aligned
        assert aligned.untyped_storage().nbytes() == k * pitch * weight.element_size()
        # Arbitrary pitch padding must not contribute to an output or a partial.
        aligned.as_strided((k, pitch), (pitch, 1))[:, n:].fill_(float("nan"))
        reference = prepare_linear_ieee(a, pack_linear_ieee_weight(weight))
        run = prepare_linear_ieee(a, aligned)
        out = run()
        equal_bits(reference(), out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        a.neg_()
        out.fill_(float("nan"))
        graph.replay()
        equal_bits(reference(), out)

    # Exercise a full K16 tail and the optimized path with negative-zero products.
    a = -torch.full((9, 2064), torch.finfo(torch.float32).tiny, device=device)
    weight = torch.zeros((4097, 2064), device=device, dtype=torch.bfloat16)
    tiny = torch.finfo(torch.bfloat16).tiny
    weight[:, 511::512] = tiny
    weight[:, -1] = tiny
    aligned = pack_linear_ieee_weight(weight, align_columns=True)
    reference = linear_ieee(a, pack_linear_ieee_weight(weight))
    equal_bits(reference, torch.full_like(reference, -0.0))
    equal_bits(reference, linear_ieee(a, aligned))


def check_short_packed_weights():
    device = "cuda"
    shapes = ((16, 3584, 256), (17, 3584, 255), (17, 3584, 256), (25, 4609, 496),
              (33, 6143, 512), (33, 6144, 512), (33, 6144, 513), (64, 12288, 511))
    for (m, n, k), dtype in product(shapes, (torch.float16, torch.bfloat16)):
        a = torch.randn((m, k), device=device).mul_(k**-0.5)
        weight = torch.randn((n, k), dtype=dtype, device=device)
        packed = pack_linear_ieee_weight(weight)
        reference = prepare_linear_ieee(a, weight)
        run = prepare_linear_ieee(a, packed)
        out = run()
        equal_bits(reference(), out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        a.neg_()
        out.fill_(float("nan"))
        graph.replay()
        equal_bits(reference(), out)


def check_edges():
    a = torch.ones((2, 3), device="cuda", dtype=torch.float32)
    w = torch.ones((2, 3), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((2, 2), device="cuda", dtype=torch.float32)
    negative = ((a._neg_view(), w, None), (a, w._neg_view(), None), (a, w, out._neg_view()))
    for x, weight, result in negative:
        try:
            linear_ieee(x, weight, out=result)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted a lazy negative tensor")
    assert linear_ieee(a[:0], w).shape == (0, 2)
    assert linear_ieee(a, w[:0]).shape == (2, 0)
    equal_bits(linear_ieee(a[:, :0], w[:, :0]), torch.zeros_like(out))

    for n, k in ((2_097_121, 1), (2, 8_388_481)):
        x = torch.ones((1, k), device="cuda", dtype=torch.float32)
        weight = torch.ones((n, k), device="cuda", dtype=torch.bfloat16)
        result = linear_ieee(x, weight, split_k=128)
        torch.testing.assert_close(result, torch.full_like(result, k), atol=0, rtol=0)
        equal_bits(result, linear_ieee(x, pack_linear_ieee_weight(weight), split_k=128))

    for m in (1, 8, 9, 17):
        x = torch.zeros((m, 129), device="cuda")
        x[:, 1::2].neg_()
        weight = torch.zeros((33, 129), device="cuda", dtype=torch.bfloat16)
        weight[:, :32].neg_()
        equal_bits(linear_ieee(x, weight, split_k=128),
                   linear_ieee(x, pack_linear_ieee_weight(weight), split_k=128))


@torch.inference_mode()
def main():
    torch.manual_seed(12)
    shapes = (
        (1, 33, 31), (4, 129, 513), (2, 4096, 4096), (9, 257, 639),
        (32, 512, 1025), (8, 4096, 2048), (9, 1024, 1040), (4, 2049, 2051),
    )
    for (m, n, k), dtype in product(shapes, (torch.float16, torch.bfloat16)):
        verify_shape(m, n, k, dtype, 512 if n >= 1024 else 128)
    check_edges()
    check_aligned_weights()
    check_short_packed_weights()
    print("Sixteen packed and row-major replay cases, flattened grids, and empty, signed-zero and negative views passed")
    print("Aligned packed weights passed FP16/BF16 replay, NaN padding and K-tail parity")
    print("Short packed weights passed FP16/BF16 bitwise parity and graph replay across tile boundaries")


if __name__ == "__main__":
    main()
