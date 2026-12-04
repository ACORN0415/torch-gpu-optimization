# Matched INT8 tile crossover on RTX 3080 and RTX 4090

Both GPUs ran source commit `99f8de8` with Python 3.10.12, PyTorch 2.14.1+cu126 and Triton 3.8.0. The fixed weights, row-level input hashes, tile settings, and peak temporary allocation records matched across all six clean processes. Driver versions differed (3080: 610.88, 4090: 560.28.03), and the RTX 4090 was shared.

Each cell reports the pooled median of nine measurements, in microseconds. The suite uses FP16 activations, INT8 weights, 32 experts with H=512 and F=1,024, and top-4 routing. The full CSVs also contain the default and auto policies.

| Tokens and routing | 3080 graph, 16 / 32 rows | 4090 graph, 16 / 32 rows | 3080 wall, 16 / 32 rows | 4090 wall, 16 / 32 rows |
|---|---:|---:|---:|---:|
| 576, balanced | 248.72 / 255.54 | 101.57 / 114.93 | 399.47 / 415.37 | 112.34 / 113.00 |
| 576, skewed | 275.02 / 252.98 | 116.98 / 107.69 | 407.15 / 410.84 | 120.25 / 111.90 |
| 640, balanced | 255.60 / 262.32 | 108.52 / 113.58 | 397.38 / 399.82 | 116.32 / 115.49 |
| 640, skewed | 282.04 / 252.42 | 126.63 / 106.32 | 399.82 / 395.40 | 124.23 / 115.45 |
| 704, balanced | 293.39 / 258.91 | 125.44 / 109.72 | 412.43 / 390.06 | 124.30 / 114.17 |
| 704, skewed | 301.14 / 269.22 | 130.55 / 118.34 | 403.75 / 393.37 | 127.47 / 118.13 |

| Tokens and routing | RTX 3080 graph winner | RTX 4090 graph winner |
|---|---:|---:|
| 576, balanced | 16 rows | 16 rows |
| 576, skewed | 32 rows | 32 rows |
| 640, balanced | 16 rows | 16 rows |
| 640, skewed | 32 rows | 32 rows |
| 704, balanced | 32 rows | 32 rows |
| 704, skewed | 32 rows | 32 rows |

These are measurements of the tested distributions and shape. The runtime tile policy remains unchanged.

[RTX 3080 run 1](run-1/moe-cross-gpu.csv) · [Run 2](run-2/moe-cross-gpu.csv) · [Run 3](run-3/moe-cross-gpu.csv) · [RTX 4090 report](../../../rtx4090/tile-policy/crossover/README.md)
