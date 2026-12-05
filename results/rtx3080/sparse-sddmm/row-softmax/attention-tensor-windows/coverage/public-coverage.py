from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import orders
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix

for name in ("cage12.tar.gz", "wiki-Vote.txt.gz", "email-Eu-core.txt.gz"):
    offsets, columns, _, shape = load_matrix(Path("results/local/spmm-matrices") / name)
    csr = sparse.csr_matrix((np.ones(columns.numel(), dtype=np.int8), columns.numpy(), offsets.numpy()), shape=shape)
    rcm, _ = orders(csr)
    # Columns retain their original ID. Renumbering cannot change a row union's cardinality.
    permuted = csr[rcm.numpy()]
    for order, matrix in (("natural", csr), ("bipartite-RCM", permuted)):
        plan = make_attention_window_plan(
            torch.from_numpy(matrix.indptr).int(), torch.from_numpy(matrix.indices).int(), shape,
        )
        print(name, order, plan.starts.numel(), plan.covered_edges, matrix.nnz, flush=True)
