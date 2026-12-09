# RTX 4090 CSR attention on graph masks: long rows, planners and degree classes

One GeForce RTX 4090 (driver 560.28.03, CUDA 12.6), measured on 2026-12-09 and 2026-12-10. A desktop application held about 2.5 GB of the GPU throughout, so the device was not exclusive. The host is an i9-13900K under the `powersave` governor; every timing process was pinned to the performance cores with `taskset -c 0-15`.

Each `YYYYMMDD_HHMM/` directory holds one run: a CSV and the `config.json` with the command line, source revision and environment. [Korean summary](README.ko.md) · [Reproduce](reproduce.md)

| Run | Content |
|---|---|
| [20261210_0001](20261210_0001/) | Planner timings, old host loops against the tensor planners |
| [20261210_0012](20261210_0012/) | Kernel timings with Fused3S, PyTorch 2.14.1 |
| [20261210_0013](20261210_0013/) | Kernel timings with turbo-gnn, PyTorch 2.4.1 |
| [20261210_0009](20261210_0009/) | Ablations: fused empty-row fill, packed key/value rows, wider Tensor Core windows |
| [20261210_0010](20261210_0010/) | A/B of the unchanged entry points between `main` and this branch |

## What changed

1. **Rows above 1,024 entries.** `make_row_buckets` raised `ValueError` for them. The plan now keeps such rows after the banded rows and cuts each into 256-entry chunks. One CTA per chunk runs an online softmax and stores a maximum, a mass and a normalized value vector; one CTA per row merges the chunks in a streaming pass. There is no degree bound. Banded rows keep their kernels. The softmax-only entry points stream long rows in two sweeps.
2. **Planners.** `make_attention_window_plan` looped over 16-row windows in Python. Both planners now use tensor operations on the device of the CSR tensors and accept CUDA inputs. The plans are element-wise equal to the old ones.
3. **Degree classes.** The bare `sampled_csr_attention` call uses four warps and one row per CTA for every band. `sampled_csr_attention_banded` reduces whole rows of short bands with one warp, streams longer bands with two, and zeroes the empty rows listed in the plan inside its first launch.

Correctness: `python -m torch_gpu_optimization.sparse.attention.checks.sparse_attention_long_rows_check` compares 405 attention and softmax cases with an FP64 reference at `atol=4e-5, rtol=3e-5`, directly and in a CUDA Graph replay after the inputs change, and 740 planner cases with copies of the old loops. On the eight graphs below every project route has a relative Frobenius error of 3e-8 to 7e-8 against FP64.

## Kernel timings

Eager wall time per call in µs: median (first–third quartile) of 15 shuffled rounds of 20 calls, all routes in one process. Q, K and V are BF16 for the project routes, FP16 for Fused3S, FP16 or FP32 for turbo-gnn; all hold the same values. "bare" is `sampled_csr_attention` with default options, the call the earlier probe used. "graph" is a CUDA Graph replay of the banded route. Ratios below 1 mean the banded route is faster.

**Fused3S is a speed reference only.** Its output has rows that differ from the FP64 reference by more than 2e-2 (column "bad rows"); the cause was not identified. turbo-gnn agrees with the reference (1e-4 in FP16, 5e-8 in FP32).

### 64 features

| Graph (rows / entries / max degree) | bare | banded | banded graph | Fused3S | bad rows | banded / Fused3S | banded, 2.4.1 | turbo-gnn FP16 | turbo-gnn FP32 | banded / turbo FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora (2.7K / 10.6K / 168) | 31.3 | 31.8 (31.6–32.4) | 8.8 | 24.6 (24.4–24.8) | 2 | 1.30 | 36.2 (35.9–39.1) | 15.6 (15.3–16.0) | 15.5 | 2.33 |
| CiteSeer (3.3K / 9.1K / 99) | 33.1 | 31.7 (31.1–31.8) | 7.1 | 21.9 (21.8–22.2) | 0 | 1.45 | 36.2 (36.1–37.3) | 12.9 (12.1–13.6) | 13.0 | 2.80 |
| PubMed (19.7K / 88.6K / 171) | 42.5 | 31.5 (31.4–31.8) | 14.8 | 35.7 (35.6–36.3) | 1 | 0.88 | 38.3 (38.1–38.5) | 25.3 (24.9–25.5) | 25.7 | 1.52 |
| ogbn-arxiv (169K / 1.17M / 436) | 606.5 | 129.9 (128.3–130.4) | 125.7 | 226.3 (221.7–233.0) | 35 | 0.57 | 129.4 (128.2–132.2) | 203.1 (202.2–210.1) | 243.1 | 0.64 |
| com-amazon (335K / 926K / 168) | 764.8 | 270.8 (269.9–271.3) | 269.2 | 428.0 (426.6–433.7) | 37 | 0.63 | 270.1 (269.0–271.2) | 347.2 (346.6–364.5) | 474.0 | 0.78 |
| amazon0505 (410K / 3.36M / 10) | 759.1 | 419.1 (417.6–423.2) | 416.4 | 696.0 (694.7–698.4) | 114 | 0.60 | 417.2 (416.6–423.4) | 591.1 (581.4–611.9) | 784.8 | 0.71 |
| Artist (50.5K / 819K / 1,238) | 152.5 | 90.9 (84.2–91.4) | 86.3 | 116.4 (107.6–116.7) | 11 | 0.78 | 91.6 (90.7–92.1) | 127.2 (125.0–127.6) | 146.8 | 0.72 |
| Blog (88.8K / 4.19M / 9,444) | 497.9 | 234.9 (234.0–241.1) | 231.1 | 1131.1 (1116.5–1205.8) | 24 | 0.21 | 239.2 (236.5–250.8) | 1017.9 (1007.7–1053.5) | 1103.3 | 0.23 |

### 128 features

| Graph | bare | banded | banded graph | Fused3S | bad rows | banded / Fused3S | banded, 2.4.1 | turbo-gnn FP16 | turbo-gnn FP32 | banded / turbo FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cora | 31.0 | 31.7 (31.5–32.2) | 14.2 | 26.6 (26.4–26.9) | 0 | 1.19 | 54.2 (51.0–60.5) | 21.6 (20.5–22.6) | 19.0 | 2.51 |
| CiteSeer | 33.3 | 31.6 (31.3–31.7) | 10.3 | 23.6 (23.4–24.2) | 1 | 1.34 | 37.2 (36.5–38.3) | 13.3 (12.4–13.7) | 13.7 | 2.80 |
| PubMed | 101.6 | 46.3 (46.0–46.6) | 23.1 | 44.4 (43.9–44.6) | 2 | 1.04 | 52.5 (52.0–52.7) | 31.9 (31.7–32.2) | 32.5 | 1.65 |
| ogbn-arxiv | 555.0 | 254.6 (253.6–258.6) | 250.8 | 351.1 (349.5–360.5) | 29 | 0.73 | 254.1 (252.8–257.1) | 262.2 (257.4–269.2) | 412.9 | 0.97 |
| com-amazon | 1903.3 | 563.7 (562.8–564.1) | 561.3 | 755.8 (755.3–756.9) | 20 | 0.75 | 562.7 (561.7–564.6) | 475.8 (474.9–480.8) | 1001.4 | 1.18 |
| amazon0505 | 1153.6 | 907.2 (906.7–907.6) | 904.6 | 1228.9 (1228.0–1229.7) | 78 | 0.74 | 907.0 (906.3–908.6) | 812.8 (810.7–833.4) | 1865.6 | 1.12 |
| Artist | 217.5 | 148.9 (146.6–149.2) | 142.8 | 157.2 (156.2–157.6) | 16 | 0.95 | 150.9 (150.4–151.3) | 171.4 (170.7–171.5) | 253.4 | 0.88 |
| Blog | 819.5 | 498.2 (496.6–534.4) | 491.3 | 1455.5 (1452.3–1494.8) | 15 | 0.34 | 474.6 (472.8–489.1) | 1268.5 (1266.6–1296.3) | 1569.2 | 0.37 |

Artist and Blog could not run before this change, so their "bare" column is the bare call after it.

Reading the tables:

- On the five graphs above 800K entries the banded route is 1.3 to 4.8 times faster than both prior implementations at 64 features. At 128 features turbo-gnn FP16 is 12% and 18% faster on amazon0505 and com-amazon and level on ogbn-arxiv.
- On Cora, CiteSeer and PubMed an eager call is host-bound. The banded route spends about 31 µs on the host for 7 to 15 µs of GPU work, and turbo-gnn is 1.5 to 2.8 times faster end to end. A CUDA Graph replay removes the host cost for the project route; the prior implementations were not measured in that mode.
- The two environments differ in PyTorch version. Compare routes within a run; the banded route appears in both as the anchor.

## Where the time goes

Each degree band was launched alone under a sweep of options (CUDA Graph replay, 64 features):

| Graph | Band (padded degree) | Rows | Entries | Best µs | Best options | Slowest setting tried, µs |
|---|---|---:|---:|---:|---|---:|
| ogbn-arxiv | 4 | 76,191 | 163,916 | 20.8 | 1 warp, 4 rows per CTA | 120.9 (4 warps, 1 row per CTA, QK tile 16) |
| ogbn-arxiv | 16 | 26,487 | 315,443 | 20.3 | 1 warp | 58.3 (same) |
| com-amazon | 4 | 209,152 | 457,504 | 142.3 | any packed setting | 417.4 (same) |
| amazon0505 | 16 | 290,298 | 2,890,153 | 269.3 | 1 warp, 1 to 4 rows per CTA | 602.2 (same) |
| Blog | 512 | 1,733 | 611,614 | 34.8 | online, 32 entries, 2 warps | 708.9 (whole row, 1 warp, QK tile 16) |
| Blog | above 1,024 | 516 | 1,212,334 | 73.8 | 256-entry chunks, 64-entry tiles, 2 warps | 133.1 (2,048-entry chunks, QK tile 16, 4 warps) |

Four warps on one short row per CTA, which is what the bare call launches, cost 3 to 6 times the best setting on bands of up to 16 entries. After the change, bands of up to 16 entries on com-amazon and amazon0505 take the same time under every setting that was tried at 128 features (307 µs and 659 µs), which points at the K and V gathers rather than the schedule. That plateau is where turbo-gnn FP16 is ahead.

Remaining costs:

- **Host path of an eager call**, about 31 µs: Triton's launch path and input validation. It dominates below roughly 100K entries.
- **K and V gathers on low-degree graphs at 128 features**, as above.
- **Clearing the output when the plan has no list of empty rows**: 70 to 220 µs on com-amazon and amazon0505 ([ablation](20261210_0009/timings.csv), `repo-banded-nofill`). The plan now carries the list.

## Planner timings

Median milliseconds over five runs ([CSV](20261210_0001/preprocessing.csv)). "loop" is the code this change replaces.

| Graph | Window plan, loop | Window plan, host | Window plan, CUDA | Row buckets, loop | Row buckets, host | Row buckets, CUDA |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 0.25 | 0.30 | 0.67 | 0.12 | 0.13 | 0.33 |
| PubMed | 1.06 | 0.85 | 0.99 | 0.34 | 0.37 | 0.38 |
| ogbn-arxiv | 16.54 | 4.53 | 1.20 | 0.71 | 0.94 | 0.42 |
| com-amazon | 8.56 | 2.90 | 1.18 | 0.86 | 1.38 | 0.47 |
| amazon0505 | 108.50 | 44.11 | 2.27 | 0.55 | 1.28 | 0.33 |
| Artist | raised | 2.13 | 1.23 | raised | 0.77 | 0.51 |
| Blog | raised | 6.49 | 1.35 | raised | 1.01 | 0.54 |

The window planner is 2 to 4 times faster on the host and up to 48 times faster on CUDA for the large graphs. On graphs of a few thousand rows the old loop was already sub-millisecond and the CUDA path is slower than either host path. The host row-bucket plan is up to 2.3 times slower than the old one (it now also separates long and empty rows) and stays near 1 ms.

## Tensor Core windows

With the default plan (`minimum=128`, `key_tile=32`) no graph but amazon0505 gets a window, and amazon0505 gets 2 windows covering 320 of 3.36M entries. A window needs 16 consecutive rows with at least 128 entries on at most 32 distinct columns, which a natural node order rarely gives. Allowing 128 distinct columns and 64 entries selects many windows (amazon0505: 24,743 windows, 96% of the entries), but those 16×128 tiles are about 6% dense.

| Graph, 64 features, graph µs | banded | hybrid, default plan | hybrid, 128 keys, minimum 128 | hybrid, 128 keys, minimum 64 |
|---|---:|---:|---:|---:|
| ogbn-arxiv | 126.0 | 164.8 | 252.2 | 210.1 |
| com-amazon | 269.0 | 343.7 | 468.1 | 401.1 |
| amazon0505 | 414.4 | 386.7 | 454.0 | 369.7 |
| Blog | 235.5 | 262.6 | 354.3 | 349.8 |

Wider windows help only on amazon0505 at 64 features (11% under the banded route) and lose everywhere else, including amazon0505 at 128 features. Fixing the selection would need a block format that splits a window's columns into small dense blocks, as Fused3S does, or a reordering pass. Neither was attempted.

## Tried without effect

- **Key and value rows in one buffer** (`repo-banded-packed-kv`): within 1% of separate buffers on every graph.
- **Feature and value sub-tiles on short bands at 128 features**: no setting beat the full tile.
- **Four warps for streamed bands**: equal or slower than two.
- **Packing rows up to 16 entries**: 7% faster on amazon0505 and 3% on ogbn-arxiv at 64 features, 5% slower on Artist and slower at 128 features. The default stays at 8.

## Not verified

- The GPU was shared with a desktop application; no run had it alone.
- Only 64 and 128 features were measured. The degree-class limits for other widths are extrapolated from element counts.
- Fused3S's mismatching rows and the FlashSparse SDDMM layout were not investigated. FlashSparse and DF-GNN were not timed.
- The prior implementations were timed eagerly only. turbo-gnn's Triton backend and its Tensor Core variant were not selected explicitly.
- Reddit, ogbn-products and other graphs with degrees above 10,000 were not available. The largest degree tested on a real graph is 9,444.
- The unchanged entry points were compared with `main` only at 64 features on four graphs ([CSV](20261210_0010/unchanged-routes.csv)); medians agree within run-to-run spread.
- The planner timings in `20261210_0001` predate the empty-row list in the row plan.
