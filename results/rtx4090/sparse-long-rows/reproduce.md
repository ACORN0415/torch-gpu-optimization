# Reproduce the graph-mask attention measurements

Run from the repository root. The graph files are `.npz` archives with `src_li`, `dst_li` and `num_nodes`: Cora, CiteSeer, PubMed and ogbn-arxiv converted from PyTorch Geometric and OGB, and com-amazon, amazon0505, Artist and Blog from the [Fused3S repository](https://github.com/HPCForge/Fused3S) `dataset/` directory. Hold the GPU lock for every GPU command and pin to the performance cores.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bench=torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_graph_bench
out=results/rtx4090/sparse-long-rows
run() { flock -x /tmp/rtx4090-research.lock taskset -c 0-15 python -m "$@"; }

run torch_gpu_optimization.sparse.attention.checks.sparse_attention_long_rows_check
run "$bench" --graphs $GRAPHS --preprocessing --out-root "$out"
# PyTorch 2.14.1 environment with the Fused3S extension built for SM89 in $F3S
run "$bench" --graphs $GRAPHS --widths 64 128 --f3s-path "$F3S" \
  --routes repo-default repo-online repo-hybrid repo-banded f3s --out-root "$out"
# PyTorch 2.4.1 environment with the turbo-gnn wheel
run "$bench" --graphs $GRAPHS --widths 64 128 \
  --routes repo-default repo-banded turbo-fp16 turbo-fp32 --out-root "$out"
run "$bench" --graphs $GRAPHS --widths 64 128 --out-root "$out" \
  --routes repo-banded repo-banded-nofill repo-banded-packed-kv repo-hybrid repo-hybrid-keys128 repo-hybrid-keys128-min64
```

A route named `repo-banded:key=value,...` overrides options of `sampled_csr_attention_banded`, for example `repo-banded:whole_degree=32,pack_degree=16`. The per-band and long-row option sweeps behind the "Where the time goes" table were run with throwaway scripts that launch one band of the plan at a time; their numbers are quoted in the report and not archived as CSV.
