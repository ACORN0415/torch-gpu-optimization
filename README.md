# PyTorch GPU optimization

[![CI](https://github.com/ACORN0415/torch-gpu-optimization/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ACORN0415/torch-gpu-optimization/actions/workflows/ci.yml)

[한국어](README.ko.md) · [Development progress](PROGRESS.md)

GPU kernel experiments and reproducible benchmarks for PyTorch and Triton. The project covers GPU scheduling, sparse linear algebra and CSR attention, and MoE inference with fused and quantized kernels.

## Start here

| Area | Implemented paths and measured scope |
| --- | --- |
| GPU scheduling | Grouped GEMM with GPU-side boundaries, fused token gathers, and Split-K comparisons. Scheduling choices depend on shape. [Grouped GEMM experiments](results/rtx3080/grouped-gemm-schedule/README.md) · [RTX 4090 Split-K](results/rtx4090/splitk-attention-followup/README.md) |
| Sparse computing | CSR SpMM and SDDMM, sparse attention with Tensor Core windows and a CSR remainder, and packed QKV. Mixed scheduling, value tiling, and placement are selectable experiments. [Sparse matrix experiments](#sparse-matrix-experiments) · [RTX 4090 CSR attention](results/rtx4090/csr-attention-followup/README.md) |
| AI inference | Fused MoE expert paths, INT8 and INT4 prototypes, and Granite decode experiments. The expert-forward comparison shows lower temporary allocation, with speed depending on token count and routing. [RTX 3080 vLLM comparison](#vllm-comparison-on-rtx-3080) · [RTX 4090 Granite decode](results/rtx4090/granite-decode/README.md) |

The Python and Triton prototypes use an installed PyTorch environment. Native CUDA comparators have separate build instructions. Most kernel experiments cover forward execution, and experimental paths are generally opt-in. [RTX 4090 runtime reports](results/rtx4090/README.md) · [Development progress and validation gaps](PROGRESS.md)


## Repository layout

The [source package](src/torch_gpu_optimization) groups kernels, benchmarks and checks by topic.

Kernel and planner modules live at the top of each topic package. Run measurements and profiling from its `benchmarks/` package and correctness checks from `checks/` where present. The `native/` directories under `linear/`, `sparse/spmm/`, and `sparse/sddmm/` contain CUDA sources and comparator tooling. Experiment-specific scripts sit beside the measurements they reproduce.

| Directory | Contents |
| --- | --- |
| [`linear/`](src/torch_gpu_optimization/linear) | Linear, GEMV, Split-K, GELU, INT8 and CUTLASS comparisons |
| [`grouped/`](src/torch_gpu_optimization/grouped) | Grouped GEMM kernels, schedules and the reference implementation |
| [`moe/`](src/torch_gpu_optimization/moe) · [`granite/`](src/torch_gpu_optimization/granite) | MoE routing, combination, quantization and Granite model experiments |
| [`sparse/`](src/torch_gpu_optimization/sparse) | SpMM, SDDMM, sparse attention and sparse weights |
| [`normalization/`](src/torch_gpu_optimization/normalization) · [`probes/`](src/torch_gpu_optimization/probes) | RMSNorm, histogram, CUDA Graph and GPU probes |
| [`scripts/`](scripts) | Histogram and Granite workflows |
| [`docs/grouped/`](docs/grouped) | Grouped GEMM design and reference implementation notes |
| [`results/`](results) | GPU measurements, offline compilation, profiles and experiment-specific reproduction scripts |

Set the source path from the repository root before running the `python -m` commands. For an editable install, run `python -m pip install -e . --no-deps` in the environment you use for the benchmarks. Use the PyTorch and Triton versions specified by the experiment.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite --help
python -m torch_gpu_optimization.grouped.checks.grouped_gemm_test
```

CI runs on GitHub-hosted runners, which have no GPU. It checks the syntax of every Python file and undefined names, the install and module imports in a CPU-only PyTorch and Triton environment, the FP16 cases of the grouped GEMM reference check on the Triton CPU interpreter, and relative links in the documentation. It does not run the CUDA kernels, the BF16 and CUDA Graph paths, the native CUDA builds or any benchmark. Verify those on a GPU with the `checks/` and `benchmarks/` modules.

## Fixed-size histogram

A PyTorch and Triton experiment for counting integer labels on an NVIDIA GPU. `fixed_histogram` accepts a one-dimensional CUDA int64 tensor and 2 to 1,024 bins in powers of two. It ignores labels outside the range and returns an int64 tensor with the requested number of bins.

The Triton kernel counts each block separately, then PyTorch sums the partial histograms on the GPU. The output length is known before the kernel runs, so the operation can avoid reading the input extrema on the CPU. The partial results use 8 MiB for 4,194,304 labels and 1,024 bins.

## Reproduce the benchmark

Tested on Linux with Python 3.10, PyTorch 2.14.1+cu126, and Triton 3.8.0.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bash scripts/probes/run_histogram.sh results/local
.venv/bin/python -m torch_gpu_optimization.probes.compile_targets
```

## RTX 3080 results

Times are in microseconds per call. Each figure is the median of five synchronized batches that repeatedly use the same input tensor. The timing includes Python dispatch and tensor allocation.

| Labels | Bins | Distribution | `torch.bincount` | Fixed `torch.histc` | Triton |
|---:|---:|---|---:|---:|---:|
| 4,194,304 | 1,024 | Uniform | 272.6 | 73.9 | 157.4 |
| 4,194,304 | 64 | About 90% in one bin, shuffled | 1,225.0 | 951.4 | 153.3 |
| 4,194,304 | 1,024 | About 90% in one bin, shuffled | 1,481.8 | 1,231.7 | 176.5 |

All four implementations agreed on the 18 benchmark cases. The fixed-range `histc` baseline was compared on valid labels because its upper endpoint is inclusive. In the CUDA Graph probe, `histc` and Triton replayed correctly after the input changed. `bincount` failed capture at a CPU–GPU copy.

[Raw RTX 3080 timings](results/rtx3080/histogram.csv) and [offline compile results](results/offline/histogram/compile-targets.csv) are included. Separate [RTX 4090 runtime results](results/rtx4090/README.md) cover the histogram, grouped GEMM, and MoE experiments. The five offline targets cover variants of Ampere, Ada, Hopper, and Blackwell.


## Grouped matrix multiplication

The grouped GEMM experiments multiply packed activations by a separate weight matrix for each group. Group sizes can change between calls. The Triton variants read the group boundaries on the GPU. On RTX 3080 with PyTorch 2.14.1+cu126, the built-in FP16 grouped operation copied the boundaries to the CPU and launched each group separately. The copy also prevented CUDA Graph capture in the probe.

We compared direct lookup, a GPU-built tile map, and a persistent scheduler adapted from the [Triton grouped GEMM tutorial](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html). The three variants share a GEMM tile implementation. The persistent variant uses packed tensors and GPU offsets to match the other implementations.

| FP16 workload | Output tile | Persistent | Direct lookup | GPU-built map |
|---|---|---:|---:|---:|
| 8 groups, 64 rows, balanced, K=128 and N=128 | 16×32 | 12.04 µs | 13.68 µs | 13.03 µs |
| 8 groups, 4,096 rows, balanced, K=1,024 and N=1,408 | 64×128 | 229.50 µs | 210.58 µs | 213.57 µs |
| 8 groups, 4,096 rows, skewed, K=1,024 and N=1,408 | 64×128 | 261.24 µs | 241.09 µs | 233.84 µs |

These timings are medians of CUDA-event measurements across batches of graph replays. All three variants matched the reference after changing the GPU offsets. Direct lookup and the persistent variant had the same peak PyTorch allocated bytes in the eight eager benchmark cases. The GPU-built map used 1,024 additional bytes in those cases. The fastest scheduler depends on shape and tile size. Measurements cover one RTX 3080, synthetic inputs, and the forward pass.

[RTX 3080 scheduling and map reuse](results/rtx3080/grouped-gemm-schedule/README.md) compares fresh and prebuilt maps at matched tiles and includes map creation and dispatch in the bundle measurements.

Run the tests and benchmarks from the repository root with the environment above.

```bash
.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_mm_probe
.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_test
.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_reference_check
mkdir -p results/local
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench)
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_graph_bench)
```

[Design and research notes](docs/grouped/plan.md) · [Eager timings and peak memory](results/rtx3080/grouped-gemm.csv) · [Matched-tile graph timings](results/rtx3080/grouped-gemm-graph.csv)

### Fusing token gathers into grouped GEMM

Pass CUDA token IDs to the direct scheduler to read input activations inside the GEMM. Each expert assignment gets its own output row, including repeated assignments of the same token. The baseline first gathers the same activations with `index_select` and then calls the same packed GEMM. The experiment covers forward execution from existing routing metadata through per-assignment output.

On the RTX 3080, for 16,384 shuffled assignments across 32 experts with skewed routing, time fell from **971.25 to 875.18 µs** and peak PyTorch allocation above the resident inputs fell from **76 to 44 MiB**. The eliminated input buffer was 16,384 × 1,024 FP16 elements. CUDA Graph replay produced the reference output after both token IDs and group offsets changed.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_gather_bench)
```

[Gather comparison CSV](results/rtx3080/grouped-gemm-gather.csv)

### Routed SwiGLU expert forward pass

The [MoE prototype](src/torch_gpu_optimization/moe/moe_forward.py) accepts GPU top-k expert IDs and probabilities. It sorts assignments, builds the route metadata in one GPU kernel, gathers tokens inside the gate/up projection, applies SwiGLU, performs the down projection, and combines the weighted expert outputs with FP32 accumulation. Direct and mapped down-projection schedulers are selectable.

With routing preparation included, the 1,024-token, 8-expert, skewed top-4 case took **584.95 µs** using separate operations and **429.40 µs** with the fused 64×128 path. Peak PyTorch allocation above resident inputs fell from approximately **32 MiB to 24 MiB**. The baseline uses the same grouped GEMM kernel and PyTorch operations for preparation, token gathering, activation, and combination. The benchmark starts with top-k IDs and probabilities and runs on one RTX 3080. It does not include router logits or a vLLM run.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench)
```

[MoE forward benchmark CSV](results/rtx3080/moe-forward.csv)

#### SwiGLU in the gate/up projection

Set `fused_swiglu=True` to compute the pair of gate/up tiles and apply SwiGLU before writing the activation. This saves the full pre-activation buffer. The epilogue holds two FP32 accumulators, so its tile configuration and performance should be checked on the target GPU.

At identical 64×128 tiles on the RTX 3080, this improved all 16 measured conditions by **1.02–1.54×** over the path with a separate SwiGLU kernel. In the 1,024-token skewed top-4 case with routing preparation, time fell from **409.43 to 381.26 µs** and peak allocation above resident inputs fell from about **24 to 12 MiB**. The Python API keeps the existing default and exposes the fused path explicitly.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench --epilogue)
```

[Matched-tile epilogue results](results/rtx3080/moe-forward-epilogue.csv)

### vLLM comparison on RTX 3080

The [comparison harness](src/torch_gpu_optimization/moe/benchmarks/moe_vllm_bench.py) calls vLLM 0.34.0's unquantized Triton `fused_experts` and this project's fused SwiGLU path with the same FP16 weights, inputs, and GPU top-k assignments. It checks both outputs against the separate-operations reference. Both implementations ran in the same Python 3.12, PyTorch 2.14.0+cu132, and Triton 3.8.0 environment. vLLM selected its default configurations because no RTX 3080-specific tuned profiles matched these shapes.

| Tokens and routing | vLLM wall | Project wall | vLLM graph | Project graph | Peak bytes above resident inputs, vLLM / project |
|---|---:|---:|---:|---:|---:|
| 256, balanced | 359 µs | 371 µs | 47 µs | 72 µs | 1.63 / 0.75 MiB |
| 1,024, skewed | 449 µs | 382 µs | 516 µs | 360 µs | 25.02 / 12.03 MiB |
| 2,048, balanced | 1,510 µs | 1,910 µs | 1,648 µs | 1,799 µs | 75.05 / 36.06 MiB |

Values are medians across three runs. Wall timings include route preparation and host dispatch. Graph timings use CUDA events during replay. The project used less peak PyTorch allocated memory in all eight cases, and timing rankings varied by shape and measurement mode. This is an expert-forward benchmark with precomputed top-k assignments.

With a separate Python 3.12 environment that has vLLM 0.34.0 installed, run `python -m torch_gpu_optimization.moe.benchmarks.moe_vllm_bench` from the desired output directory. [Three-run CSV](results/rtx3080/moe-vllm.csv)

#### Tuning the two projections separately

`moe_forward(..., config=..., down_config=...)` allows different tiles for the gate/up and down projections. In a 40-combination graph sweep tuned on balanced routing at 2,048 tokens, the best pair used 128×64 for gate/up and 64×128 for down (K tile 32 for both).

Three fresh samples per size and distribution were evaluated with those settings fixed, including held-out token counts of 1,792 and 2,304. At 2,048 balanced tokens the default and selected tiles took **1,245 and 1,254 µs** wall time. At 2,304 balanced tokens their wall times were **1,592 and 1,733 µs**. The API retains the default tiles. Compare timings within the same validation session.

```bash
# Use the isolated environment with vLLM 0.34.0.
python -m torch_gpu_optimization.moe.benchmarks.moe_tile_tune
```

[Tile sweep](results/rtx3080/moe-tile-sweep.csv) · [Held-out validation](results/rtx3080/moe-tile-validation.csv)

#### Memory-saving output combination

Set `fused_combine=True` to multiply by each routing probability and accumulate into a per-token FP32 buffer in the down projection. This removes the full per-assignment output tensor. FP32 atomics can add contributions in different orders, so deterministic mode uses the fixed-order reduction. The default is the fixed-order path.

With 1,024 tokens, hidden size 1,024, intermediate size 256, and balanced top-8 routing, peak allocation above resident inputs fell from **20.06 to 8.13 MiB**. Median wall time changed from **459 to 471 µs**. Timing was workload-dependent, and the smallest cases stored less data with the ordered path. The FP16/BF16 reference, changed-routing CUDA Graph replay, and deterministic fallback checks passed.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_combine_bench)
```

[Three-run output-combination results](results/rtx3080/moe-combine.csv)

### Small-batch routing in one kernel

Set `route_kernel_sort=True` to fuse the stable expert sort, expert offsets, and forward/inverse assignment mapping for up to 512 assignments. Larger batches fall back to the existing CUDA sort. The fused route preserves the exact metadata order, including repeated expert IDs.

On the RTX 3080, for 128 tokens and top-4 balanced routing, metadata preparation went from **147 to 67 µs** and expert forward from **375 to 277 µs**. CUDA Graph execution of the expert forward went from **84.66 to 60.95 µs**. These are medians across three runs with the same SwiGLU expert implementation. The option stays explicit.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_route_bench)
```

[Small-batch routing results](results/rtx3080/moe-route.csv)

### Fused router top-k and normalization

`fused_topk_softmax` selects experts and normalizes the selected logits in a single kernel. It accepts finite FP16, BF16, or FP32 CUDA logits, emits FP32 probabilities, and orders tied scores by expert ID. `moe_forward_from_logits` connects this router to the existing expert path.

In the 32-token, 32-expert, top-2 case, batched CUDA Graph measurements on RTX 3080 put router GPU time at **11.28 µs** for PyTorch `topk` plus softmax and **1.45 µs** for the fused router. Plain router calls took **63.49 and 65.49 µs**, respectively. In the matched expert forward, graph GPU time fell from **63.55 to 51.34 µs**. These are medians over three runs, with 16 calls packed into each measured graph replay. The test starts at router logits and does not include the projection that produces logits.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_router_bench)
```

[Router benchmark](results/rtx3080/moe-router.csv)

### Router projection fused with top-k

`fused_linear_topk` projects FP16 or BF16 activations to up to 128 expert scores and immediately selects and normalizes top-k. It writes the selected IDs and probabilities without allocating a full score matrix. `moe_forward_from_projection` connects it to the expert path.

For 32 tokens and 32 experts on RTX 3080, wall time for projection and routing fell from **111.46 to 68.92 µs** versus a separate PyTorch matrix multiply plus the Triton top-k router. Whole-forward time fell from **405.88 to 350.46 µs**. At 256 tokens and 128 experts, router CUDA Graph time rose from **5.43 to 7.90 µs**, and whole-forward wall time was nearly unchanged. This is an optional small-batch path.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_linear_router_bench)
```

[Projection and top-k comparison](results/rtx3080/moe-linear-router.csv)

### Weight-only INT8 MoE

`quantize_expert_weights` stores symmetric INT8 weights and one FP32 scale per expert output channel. The direct grouped GEMM loads INT8 codes, converts them to the input floating dtype for the dot product, and applies the scales to the FP32 accumulator. It avoids materializing a full dequantized weight tensor. Activations remain FP16 or BF16. Packing is done once outside the inference benchmark.

On the RTX 3080, the 32-expert, 1,024-token case used **216 → 108.47 MiB** of resident expert weights, including scales. Its median forward time was **895.94 → 919.70 µs** over three runs. For 64 tokens, CUDA Graph time was **220.03 → 164.27 µs**, while ordinary wall time was similar. Across four synthetic inputs, relative output L2 error against FP16 was **1.23–1.37%**. These figures measure numerical error at the expert output. End-to-end model quality and comparisons against torchao or vLLM's INT8 kernels are outside this experiment.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_quantization_bench)
```

[Weight residency, latency, and output error](results/rtx3080/moe-int8.csv)

#### Matched vLLM INT8 comparison

The [INT8 comparison harness](src/torch_gpu_optimization/moe/benchmarks/moe_int8_vllm_bench.py) supplies the same INT8 codes, FP32 per-channel scales, FP16 activations and top-k assignments to vLLM 0.34.0 Triton W8A16 and the project. Both run on the same Python 3.12 and PyTorch 2.14.0+cu132 environment. The vLLM runs used default configs because matching RTX 3080 tuning files were unavailable.

| Shape | Wall time vLLM / project | CUDA Graph GPU time vLLM / project | Peak temporary allocation vLLM / project |
|---|---:|---:|---:|
| 64 tokens, balanced | 438 / 366 µs | 101 / 162 µs | 0.82 / 0.38 MiB |
| 1,024 tokens, balanced | 768 / 684 µs | 714 / 639 µs | 37.53 / 18.03 MiB |
| 1,024 tokens, skewed | 1,123 / 891 µs | 1,096 / 870 µs | 38.53 / 19.03 MiB |

Values are medians of three runs. The INT8 outputs had at most **0.042% relative L2 difference** between implementations. The two INT8 paths share the same resident weights. The memory figures measure additional allocations during each forward call. The project used less temporary memory in all eight cases. vLLM was faster in batched graph replay in the six cases with at most 256 tokens.

[Matched FP16 and INT8 results](results/rtx3080/moe-int8-vllm.csv)

#### RTX 3080 short-batch INT8 tile configuration

The [INT8 tuning harness](src/torch_gpu_optimization/moe/benchmarks/moe_int8_tile_tune.py) selected a 16×128×64 tile for both projections using 64 tokens, 32 experts and both routing distributions. It then fixed the configuration for three samples per validation case, including held-out token counts of 32, 96, and 256. The expert dimensions were H=512 and F=1,024, and vLLM used default W8A16 settings on the same environment and weights.

```python
tile = dict(BLOCK_M=16, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=2, GROUP_M=1)
# Pass config=tile and down_config=tile to moe_forward with weight_scales.
```

At 64 balanced tokens, CUDA Graph time was **166.66 µs** with the project defaults, **91.52 µs** with the selected tile, and **102.18 µs** in vLLM. At the held-out 256-token skewed case the times were **245.69, 157.88, and 225.28 µs**, respectively. The tuned path used the same peak temporary allocation as the project default. These results apply to the tested RTX 3080 expert shapes. Runtime defaults stay unchanged.

[Tuning measurements](results/rtx3080/moe-int8-tile-sweep.csv) · [Validation samples](results/rtx3080/moe-int8-tile-validation.csv)

### Experimental group-wise INT4 weights

`pack_int4_expert_weights` stores two symmetric INT4 codes per byte with FP32 scales for groups of 32, 64, or 128 input channels. The direct grouped GEMM unpacks and scales its own weight tile. Choose an even K tile that divides the group size. Pass `int4_group=64` and the two scale tensors as `weight_scales` to use the 64-channel format.

| 32 experts, 1,024 tokens | FP16 | INT8 | INT4 (64-channel groups) |
|---|---:|---:|---:|
| Expert weight storage | 216.00 MiB | 108.47 MiB | 60.75 MiB |
| Wall time | 915 µs | 917 µs | 1,920 µs |
| Relative output L2 error vs FP16 | 0% | 1.37% | 18.94% |

These RTX 3080 timings are medians of three runs. Packed INT4 reduces storage, and the unpack/scale path increases latency in the tested large workload. Output error was measured on synthetic expert inputs. This is an experimental format, with the existing FP16 and INT8 paths retained.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_int4_bench)
```

[FP16, INT8 and INT4 measurements](results/rtx3080/moe-int4.csv)

### Repeat the same INT8 workload on another GPU

Run the same commit and Python environment on both machines. This harness uses CPU-generated fixtures, fixed tile configurations, and three measurements per condition. It records the commit, GPU, driver, versions, and fixture hashes. Compare runs with matching hashes and software versions, and keep the output directories separate.

```bash
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --out results/local/cross-gpu
```

The standard run compares the project kernels without vLLM. Use `--with-vllm` in a compatible vLLM environment on both devices to include its default W8A16 path. Compare wall and CUDA Graph timings independently.

The [RTX 3080 baseline](results/rtx3080/cross-gpu/) and [matched RTX 4090 run](results/rtx4090/cross-gpu/README.md) used project kernels at source commit `5829980` with identical fixture hashes. In CUDA Graph replay on both GPUs, the 16-row tile led at 32, 64, and 256 tokens, while the 32-row tile led at 1,024 tokens.

#### Ordered output combination with bounded workspace

`combine_chunk_cols` processes columns of the down projection in stripes and reuses the assignment buffer. Each stripe is reduced in the original token assignment order without atomics. The option works with FP16, BF16, INT8, and packed INT4 on the direct scheduler. It can be used with deterministic algorithms enabled.

| 1,024 tokens, balanced top-8 | Wall time | CUDA Graph GPU time | Peak temporary allocation |
|---|---:|---:|---:|
| Full ordered buffer | 465 µs | 363 µs | 20.06 MiB |
| FP32 atomics | 502 µs | 377 µs | 8.13 MiB |
| Ordered, 128-column stripes | 1,429 µs | 417 µs | 8.06 MiB |
| Ordered, 256-column stripes | 883 µs | 371 µs | 10.06 MiB |

These are medians of three RTX 3080 runs. Smaller stripes trade GPU memory for extra launches. They are an explicit option. The default remains the full ordered reduction.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_chunked_combine_bench)
```

[Three-run RTX 3080 results](results/rtx3080/moe-chunked-combine.csv) · [RTX 4090 timings and workspace comparison](results/rtx4090/chunked-combine/README.md)

#### Opt-in INT8 tile policy

`auto_int8_tiles=True` selects a 16-row tile at 32–256 tokens and a 32-row tile at 257–1,024 tokens for the supported RTX 3080/4090 FP16-activation, INT8-weight direct SwiGLU shape (32 experts, H=512, F=1,024, top-2 or top-4). Outside the measured range and shape, the default applies. Explicit tiles, atomic combine, and chunked combine bypass the policy.

On RTX 3080, the selected path reduced median CUDA Graph time in all ten eligible held-out cases, compared with the default tile. The 128-token balanced case went from **186.83 to 104.01 µs** in CUDA Graph replay while wall time increased from **303.28 to 311.33 µs**. At 1,536 tokens it fell back to the default. The selection is opt-in because wall-time improvements were mixed. On RTX 4090, all ten eligible held-out cases also improved in CUDA Graph replay. At 128 balanced tokens, graph time fell from **73.28 to 37.85 µs** and wall time rose from **96.86 to 100.58 µs**. The 16-row tile still led at 257, 384, and 512 tokens in the explicit tile comparison. [RTX 4090 verification and cutoff measurements](results/rtx4090/tile-policy/README.md)

```bash
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite transition --out results/local/tile-transition
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite held-out --out results/local/tile-held-out
```

[RTX 3080 transition data](results/rtx3080/tile-policy/transition/) · [Held-out validation](results/rtx3080/tile-policy/held-out/)

The [matched 3080/4090 crossover results](results/rtx3080/tile-policy/crossover/README.md) show that graph timing at 576 and 640 tokens depends on routing distribution on both GPUs. The runtime policy is unchanged.

### Real Granite MoE checkpoint validation

The harness runs the public [Granite 3.0 1B A400M Instruct](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct) checkpoint with its original router, attention, and generation code. It compares the upstream expert implementation with this project's ordered FP16, column-chunked FP16, atomic FP16, W8A16, and native W8A8 experts. Model and [WikiText test data](https://huggingface.co/datasets/Salesforce/wikitext) revisions are pinned in `granite_prepare.py`.

Use a Python 3.10 environment with PyTorch 2.14.1+cu126 and Triton 3.8.0 on both GPUs. Extra dependencies can be isolated from the existing benchmark environment as shown. The checkpoint is downloaded once and reused for all modes.

```bash
mkdir -p results/local
.venv/bin/python -m pip install --target results/local/granite-deps \
  'transformers==5.20.0' 'tokenizers==0.23.3' 'huggingface-hub==2.5.0' \
  'pyarrow==25.0.0' 'safetensors==0.8.0'
export PYTHONPATH="$PWD/results/local/granite-deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
HF_HUB_DISABLE_XET=1 .venv/bin/python -m torch_gpu_optimization.granite.granite_prepare results/local/granite-input
bash scripts/granite/validate_moe.sh results/local/granite-input results/local/granite-validation
```

Each mode runs in a separate process. The default evaluates 8,192 WikiText tokens. The latency samples cover 128/512-token prefill and greedy generation of 12 tokens from a 128-token prompt, including prefill. The measured allocator footprint is PyTorch CUDA memory within the process. WikiText perplexity covers the sampled text; the greedy run uses one prompt.

[RTX 3080 real-model results](results/rtx3080/granite-moe/README.md) cover all six modes. Column-chunked FP16 preserved all 8,192 ordered next-token choices and traded latency for a smaller workspace. W8A16 saved 1,146 MiB of resident model memory. The native W8A8 path is opt-in and had higher latency and perplexity than W8A16 in this run.

[RTX 4090 real-model results](results/rtx4090/granite-moe/README.md) reproduce the same checkpoint and 8,192-token evaluation. An initial 512-token prefill result favored W8A8, but the [repeated decode experiment](results/rtx4090/granite-decode/README.md) did not reproduce a consistent first-token benefit. W8A8 also had slower decode and higher perplexity in the measured workloads.

### Single-token W8A16 decode

Pass `single_token_gemv=True` to `moe_forward` to opt into GEMV for a single token with INT8 weights, per-output scales, fused SwiGLU, and ordered combination. The grouped path handles longer inputs and configurations that do not use this combination. The option defaults to off. Reduction GEMV uses the grouped path when either projection K exceeds 4,096. Select `single_token_gemv="ordered"` to use the grouped GEMM accumulation order with direct assignment. Benchmark outputs record local input hashes and runtime versions.

After preparing the pinned Granite inputs above, run `python -m torch_gpu_optimization.granite.checks.granite_decode_gemv_test` and add `--gemv --greedy` to `python -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench` to compare cached decode latency, fixed-continuation logit error, and free-running greedy choices. [RTX 4090 experiment](results/rtx4090/granite-gemv/README.md)

[RTX 3080 runtime validation](results/rtx3080/granite-gemv/README.md) measured an 8.1–9.2% decode latency reduction and identical greedy continuations for all 12 prompts at 12 generated tokens. At 128 generated tokens, 11 of 12 matched in full.

The [RTX 4090 runtime follow-up](results/rtx4090/granite-gemv/runtime128/README.md) reduced cached decode latency by 14.8–15.5%. At 128 free-running tokens per prompt, 10 of 12 continuations matched grouped W8A16 in full.

On the RTX 4090, `single_token_gemv="ordered"` reused grouped projection accumulation and matched grouped logits on all 1,536 tested teacher-forced positions, while reducing cached decode time by about 15%. [Divergence replay and runtime comparison](results/rtx4090/granite-gemv/parity/README.md)

[RTX 3080 ordered GEMV validation](results/rtx3080/granite-gemv/ordered/README.md) measured an 8.1–9.5% decode latency reduction and matched all 12 greedy continuations at 128 generated tokens.

[RTX 3080 long decode](results/rtx3080/granite-gemv/ordered/long-decode/README.md) confirmed 9.9–11.5% lower cached decode latency at the 64- and 128-step checkpoints across three fresh processes.

The [RTX 3080 Granite prefill tile study](results/rtx3080/granite-moe/prefill-tiles/README.md) found modest fixed-tile gains on some prompts. Automatic selection did not reproduce them on new prompts, so the Granite shape uses the previous default.

[Small-batch Linear + GELU](results/rtx3080/linear-gelu/README.md) compares a fused Triton prototype with PyTorch eager and fixed-shape autotuned compilation. One FP16 shape showed a repeatable graph latency gain. The compiler matched the prototype's kernel count and output-only allocation in the profiled shapes.

[RTX 3080 MoE weight quantization and torchao](results/rtx3080/granite-moe/torchao/README.md) compares grouped and per-expert quantized paths using the same Granite weights and routing. Full-model packed INT4 cut resident allocation to 890–962 MiB, with a higher 512-token prefill latency and an increase in WikiText perplexity relative to W8A16.

[Mixed INT8/INT4 Granite projections](results/rtx3080/granite-moe/mixed-weights/README.md) reduced resident allocation by 339 MiB versus all INT8 when packing gate/up at INT4 group 64. The paired runs show the resulting prefill and output-quality tradeoff across two WikiText samples.

[RTX 3080 vLLM MoE combine comparison](results/rtx3080/vllm-combine/README.md) reproduces the matched down-projection boundary and measures ordered stripe widths against the same vLLM source.

## Sparse matrix experiments

[RTX 4090 Split-K and hybrid attention follow-up](results/rtx4090/splitk-attention-followup/) compares native CUTLASS, Triton partition scheduling, direct BF16 output and QK feature tiles.

- [FP32 CSR SpMM on RTX 3080](results/rtx3080/sparse-spmm/) compares row scheduling and splitting with PyTorch CUDA CSR.
- [FP32 SDDMM on RTX 3080](results/rtx3080/sparse-sddmm/) compares fused sampled dots, direct CSR offsets and compact tile plans.
- [FP16 and BF16 Split-K linear on RTX 3080](results/rtx3080/linear-splitk/) compares small-batch GEMM against PyTorch.
- [Fixed-order FP32 linear with register upcast](results/rtx3080/linear-ieee/) measures a low-precision weight path with fixed IEEE reduction.
- [RTX 4090 IEEE linear and sparse follow-up](results/rtx4090/ieee-sparse-followup/) covers packed weights, hybrid SDDMM and SpMM library comparisons.
- [RTX 4090 pitched SDDMM and narrow SpMM](results/rtx4090/sddmm-pitch-followup/) measures direct producer writes, INT8 quantization, bitmap plans and narrow tiles.
- [RTX 4090 CSR attention follow-up](results/rtx4090/csr-attention-followup/) measures online schedules, CTA order, tail peeling and packed QKV.

- [Prepared batched residual RMSNorm on RTX 3080](results/rtx3080/residual-rms-norm/) compares the Granite rounding contract with eager and compiled PyTorch.

[RTX 4090 linear and sparse validation](results/rtx4090/runtime-coverage/) includes biased MLP, Split-K, dense INT8, residual RMSNorm, CSR SpMM, SDDMM, and sparse attention.
