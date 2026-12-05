# CUTLASS and Triton FP16 linear on RTX 3080

[한국어](README.ko.md)

Triton was faster at M=1 and M=16 than the fastest CUTLASS configuration tested. The providers were effectively tied at M=65. CUTLASS led at M=129 and M=512, where the fastest Triton variant was the unsplit kernel. PyTorch led at M=1 overall.

| M × N × K | PyTorch | Best Triton | Best CUTLASS |
| --- | ---: | ---: | ---: |
| 1 × 512 × 4096 | 11.18 | 12.74 Stream-K | 13.60 Stream-K |
| 16 × 2048 × 4096 | 39.55 | 31.54 Split-K | 32.62 Split-K |
| 65 × 2048 × 1024 | 22.94 | 13.70 regular | 13.82 regular |
| 129 × 4096 × 2048 | 79.50 | 61.17 regular | 59.45 regular |
| 512 × 4096 × 4096 | 325.28 | 331.65 regular | 316.27 Stream-K |
| 65 × 2049 × 1025 | 35.90 | 24.78 regular | Alignment rejected |

| M × N × K | Triton Split-K | CUTLASS Split-K | Triton Stream-K | CUTLASS Stream-K |
| --- | ---: | ---: | ---: | ---: |
| 1 × 512 × 4096 | 13.15 | 16.24 | 12.74 | 13.60 |
| 16 × 2048 × 4096 | 31.54 | 32.62 | 32.50 | 35.35 |
| 65 × 2048 × 1024 | 18.53 | 16.71 | 22.18 | 14.21 |
| 129 × 4096 × 2048 | 106.21 | 80.61 | 269.86 | 59.78 |
| 512 × 4096 × 4096 | 1032.91 | 405.07 | 1250.94 | 316.27 |

Times are CUDA Graph replay medians in µs. Each of three processes used a separate seed and seven interleaved batches of 50 replays per method. The harness uses the same FP16 tensors and output buffer for all methods, with FP32 accumulation and no bias. Compilation, plan initialization and allocations are outside replay timing. Each supported run checked every output against an FP64 reference rounded to FP16, filling the output with NaNs before each check. It also checked replay after negating the input. All 162 supported method, shape and seed combinations passed with `atol=0.125, rtol=0.002`. The maximum absolute deviation before replay was 0.25.

CUTLASS v3.8.0 uses native SM80 FP16 tensor-op operators compiled for SM86. We measured two threadblock tiles, 64×64×32 and 128×128×32, for regular GEMM, parallel Split-K with four slices, and the automatic Stream-K scheduler. Triton uses four slices for Split-K and one worker per SM for Stream-K. The CUTLASS Stream-K scheduler can choose a data-parallel schedule. The odd-stride case is unsupported by the tested CUTLASS kernels' eight-element vector alignment. Tile tuning and padding were outside this sweep. [CUTLASS Ampere Stream-K example](https://github.com/NVIDIA/cutlass/blob/v3.8.0/examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk.cu)

Both Split-K implementations reserve 512 KiB at M=16. At M=1 the fastest Triton Stream-K uses 34 KiB versus about 2 MiB for the fastest CUTLASS Stream-K. At M=65 the fastest CUTLASS Stream-K instead uses about 32 KiB versus 544 KiB for Triton. The CSVs report algorithm workspace, excluding input, output, and runtime bookkeeping. PyTorch's internal scratch is unspecified.

## What the source comparison explains

CUTLASS v3.8.0 scores Stream-K schedules using the number of output tiles, K iterations per tile, available SMs, and resident blocks per SM. It can keep most tiles in ordinary data-parallel waves and split K only for the remaining work, or use ordinary GEMM for all tiles when the score is unfavorable. The Stream-K kernel combines partials either in the finishing block or in dedicated reduction blocks within the same launch. One kernel in an Nsight trace therefore covers both possibilities. [Scheduling heuristic](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/threadblock/threadblock_swizzle_streamk.h#L243-L395) · [Reduction dispatch](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/kernel/gemm_universal_streamk.h#L960-L1074)

The original Triton Stream-K path divides the full stream of output-tile K iterations across a fixed grid. Whole tiles store directly. Tiles crossed by a worker boundary write FP32 partials and use a second kernel. For 129 × 4096 × 2048, its 16 × 64 × 32 configuration creates 576 output tiles for 68 workers, while the CUTLASS 64 × 64 × 32 configuration starts from 192 output tiles. Raising Triton's tile height and changing the worker count and pipeline together reduced its profiled producer median from 245.58 to 63.97 µs. The original reduction took 2.27 µs. Most of the original gap was in the producer. The profile measures those stages and the tuning changed several parameters together, so it does not quantify the separate effects of tile shape, scheduling, and memory traffic. [Triton scheduling and workspace](../../../../src/torch_gpu_optimization/linear/linear_splitk.py#L552) · [Tile and pipeline experiment](stream-tiles/)

The two parallel Split-K paths both launch a separate reducer. In the odd deep-K follow-up, changing only the Triton partition boundaries moved the 3 × 255 × 32,771 median from 30.37 to 30.66 µs. In the padded CUTLASS output-view profile, input packing and reduction took 2.75 and 4.58 µs, respectively, while the CUTLASS and Triton producers measured 27.36 and 26.99 µs. This identifies where the measured overhead occurs for that input and wrapper. [Split-K source and matched experiment](deep-k/odd-packed/padded-cutlass/source-comparison/)

## Nsight Systems

Over 32 eager calls at M=16, the Triton Split-K producer and reduction medians were 27.92 µs and 2.18 µs. CUTLASS measured 29.57 µs and 2.27 µs. At M=129 the Triton Stream-K producer took 247.55 µs and reduction 2.35 µs. CUTLASS's 64×64 Stream-K and regular GEMM each used one kernel, with medians of 64.81 µs and 63.46 µs. Profiling ran independently of Graph timing.

[Triton Split-K](case-1-triton-splitk.csv) · [CUTLASS Split-K](case-1-cutlass-splitk-64.csv) · [Triton Stream-K](case-3-triton-streamk.csv) · [CUTLASS Stream-K](case-3-cutlass-streamk-64.csv) · [CUTLASS GEMM](case-3-cutlass-basic-64.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, CUDA compiler 12.6.85, CUTLASS `afa1772203677c5118fcd82537a9c8fefbcc7008`.

```bash
nvcc -std=c++17 -O3 -arch=sm_86 --expt-relaxed-constexpr -Xcompiler=-fPIC \
  -shared -I/path/to/cutlass/include src/torch_gpu_optimization/linear/native/cutlass_linear_compare.cu -o /tmp/cutlass-linear.so
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench --library /tmp/cutlass-linear.so \
    --seed "$seed" --out "/tmp/cutlass-seed-$seed.csv"
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --sample=none -o /tmp/cutlass-profile python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench \
  --library /tmp/cutlass-linear.so --case 3 --profile triton-streamk
nsys stats --report cuda_gpu_kern_sum --format csv /tmp/cutlass-profile.nsys-rep
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv)

[Stream-K tile height and producer pipeline follow-up](stream-tiles/)

[Wider output tiles and grouped prefix for tail-only Split-K](tail-tiles/)

[Small-M, deep-K comparison against CUTLASS](deep-k/)
