# CUDA Graph measurement budget for CSR SpMM tuning

[한국어](README.ko.md)

Candidate SpMM kernels still use one shared, overwritten output. The tuner now queues all candidate timing intervals on the caller's stream and waits for the last stop event once per round. It uses one warmup product before each timed interval. Optional `products_per_graph` controls the maximum number of products captured into a graph. The tuner chooses a divisor of the requested products per sample so each event interval measures exactly the requested work.

| Mode | Rounds | Products per timing sample | Products per captured graph |
| --- | ---: | ---: | ---: |
| Previous tuner | 5 | 50 | 1 |
| Round synchronization | 5 | 50 | 1 |
| Bundled | 5 | 50 | 10 |
| Quick single | 3 | 20 | 1 |
| Quick bundled | 3 | 20 | 10 |

The benchmark runs three warmed tuning trials per mode in each of three processes. Wall time includes building plans, GPU upload, graph capture and measuring the candidates. The previous tuner is loaded from commit `9f2ba2a`. It measures the same candidate implementations with one synchronization and one graph warmup replay per interval. Its capture code and the new tuner share the same SpMM kernels. The GPU allocator counters cover incrementally allocated PyTorch tensors, excluding graph executable and driver storage.

The independent performance check runs all eligible candidates against a changed dense input and compares graph outputs to a CPU FP64 reference. We compare the chosen candidate's independently measured replay median with the fastest candidate in its process. This estimates ranking accuracy under the measured conditions. It does not time the tuning graph as an application graph.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, benchmark source `8d1863a`.

## Results

Medians of nine tuned runs per mode, in ms.

| Matrix | Previous tuner | Round synchronization | Bundled | Quick single | Quick bundled |
| --- | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 149.41 | 149.56 | 148.47 | 114.22 | 116.29 |
| ca-GrQc | 51.32 | 50.23 | 49.76 | 24.96 | 27.08 |
| p2p-Gnutella31 | 74.71 | 73.66 | 74.52 | 53.78 | 55.47 |
| ca-HepTh | 93.83 | 93.45 | 94.23 | 45.93 | 46.93 |

Quick bundled tuning reduced wall time by 22–50% versus the previous tuner. Its selected kernels were at most 1.7% slower than each process's fastest independently measured candidate across all 36 trials. Quick single took slightly less time, but selected a candidate 11.6% slower in one ca-GrQc process. The equal-work modes had similar wall times across the four cases. The default retains five rounds of 50 products with one product per graph. To use the measured shorter configuration, pass `rounds=3, replays=20, products_per_graph=10` to `tune_csr_spmm`.

Nsight captured tuning of six candidates on ca-GrQc. Reference synchronization calls and graph launches numbered 30 and 1,530. The updated single mode used 5 waits and 1,500 graph launches, the equal-work bundled mode 5 and 150, and quick bundled 3 and 36. The reference uses an untimed graph replay before each sample and the new modes warm up with an ordinary product. A new mode's first sample can therefore include its first graph launch. [CUDA API summaries](profile/)

## Reproduce

```bash
git show 9f2ba2a:sparse_spmm_tune.py > /tmp/spmm-tune-reference.py
for phase in 1 2 3; do
  for spec in 'bcsstk17.tar.gz 64' 'ca-GrQc.txt.gz 64' 'p2p-Gnutella31.txt.gz 32' 'ca-HepTh.txt.gz 64'; do
    read -r matrix width <<< "$spec"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_tune_batch_bench --baseline /tmp/spmm-tune-reference.py \
      --matrix "/path/to/matrices/$matrix" --width "$width" --phase "$phase" --out "${matrix%%.*}-w$width-$phase"
  done
done
```

To trace tuning, add `--profile reference`, `single`, `bundled`, `quick-single`, or `quick` to the ca-GrQc command. Run Nsight Systems with `--trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`.

[Correctness checks](correctness.txt)
