"""Focused CUDA correctness checks for the prepared residual."""

import torch

from sparse_weight_residual import PreparedResidual
from sparse_weight_split_bench import int32_csr


def main():
    weights = torch.zeros(4, 65536, device="cuda", dtype=torch.float16)
    weights[1, 65535] = 2
    weights[2, 32768] = -3
    weights[3, 100:117] = 1
    csr = int32_csr(weights)
    for compact in (True, False):
        residual = PreparedResidual(csr, compact=compact)
        rhs = torch.ones(17, 65536, device="cuda", dtype=torch.float16).t()
        out = torch.ones(17, 4, device="cuda", dtype=rhs.dtype).t()
        assert residual._add_to_fresh_output(rhs, out) is out
        torch.testing.assert_close(out, 1 + weights @ rhs, atol=0, rtol=0)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out.fill_(1)
            residual._add_to_fresh_output(rhs, out)
        rhs.fill_(2)
        graph.replay()
        torch.testing.assert_close(out, 1 + weights @ rhs, atol=0, rtol=0)
        residual._add_to_fresh_output(rhs[:, :0], out[:, :0])
    print("Passed uint16 boundary, empty row and width, tile tail, strided views and changed-input replay")


if __name__ == "__main__":
    main()
