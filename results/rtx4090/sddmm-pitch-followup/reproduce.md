# Reproduce the RTX 4090 SDDMM and SpMM follow-up

Source revision `ad556bca1942901b5ec9d199b6124746bf61368d`. Run from the repository root with the [source environment](../../../README.md#repository-layout).

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
p=.venv/bin/python
stage="$PWD/results/local/rtx4090-sddmm-pitch"
matrix="$stage/matrices"
mkdir -p "$matrix"
"$p" -m pip install 'numpy==2.2.6' 'scipy==1.15.3'

curl -fLsS https://sparse.tamu.edu/MM/HB/bcsstk17.tar.gz -o "$matrix/bcsstk17.tar.gz"
curl -fLsS https://sparse.tamu.edu/MM/vanHeukelum/cage12.tar.gz -o "$matrix/cage12.tar.gz"
for name in email-Eu-core wiki-Vote ca-GrQc ca-AstroPh p2p-Gnutella08 p2p-Gnutella31; do
  curl -fLsS "https://snap.stanford.edu/data/$name.txt.gz" -o "$matrix/$name.txt.gz"
done
(cd "$matrix" && sha256sum -c ../../../rtx4090/sddmm-pitch-followup/fixtures.sha256)

git clone --branch v3.8.0 https://github.com/NVIDIA/cutlass.git "$stage/cutlass"
test "$(git -C "$stage/cutlass" rev-parse HEAD)" = afa1772203677c5118fcd82537a9c8fefbcc7008
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_89 --shared -Xcompiler=-fPIC \
  -I"$stage/cutlass/include" src/torch_gpu_optimization/linear/native/cutlass_ieee_partials.cu \
  -o "$stage/cutlass-ieee.so"
```

[SuiteSparse Matrix Collection](https://sparse.tamu.edu/) · [Stanford SNAP datasets](https://snap.stanford.edu/data/)

## Correctness and CPU preparation

```bash
sddmm=torch_gpu_optimization.sparse.sddmm.benchmarks
spmm=torch_gpu_optimization.sparse.spmm.benchmarks
weight=torch_gpu_optimization.sparse.weights.benchmarks
ieee=torch_gpu_optimization.linear.benchmarks.linear_ieee_cutlass_bench
"$p" -m "$sddmm.sparse_sddmm_column_mapping_check"
"$p" -m torch_gpu_optimization.sparse.spmm.checks.sparse_spmm_natural_check
"$p" -m torch_gpu_optimization.linear.checks.linear_ieee_check
CUDA_VISIBLE_DEVICES='' "$p" -m "$sddmm.sparse_sddmm_column_preparation_bench" \
  --matrices "$matrix"/{bcsstk17.tar.gz,wiki-Vote.txt.gz,email-Eu-core.txt.gz,cage12.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz,ca-GrQc.txt.gz} \
  --rounds 15 --out "$stage/direct-prep.csv"
```

## GPU sweeps

```bash
"$p" -m "$sddmm.sparse_sddmm_producer_bench" --matrices "$matrix"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --widths 79 127 257 --seeds 17 83 --dtypes bf16 fp16 --minimum 64 --out "$stage/producer-primary.csv"
"$p" -m "$sddmm.sparse_sddmm_producer_bench" --matrices "$matrix"/{bcsstk17.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz} \
  --widths 17 128 383 --seeds 101 --dtypes bf16 --minimum 96 --reduction 128 --out "$stage/producer-heldout.csv"
"$p" -m "$sddmm.sparse_sddmm_int8_bench" --matrices "$matrix"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --features 79 128 257 512 --seeds 13 83 --dtypes fp16 bf16 --minimum 64 --out "$stage/int8-primary.csv"
"$p" -m "$sddmm.sparse_sddmm_int8_bench" --matrices "$matrix"/{bcsstk17.tar.gz,ca-GrQc.txt.gz,cage12.tar.gz} \
  --features 17 128 257 512 --seeds 101 --dtypes bf16 --distributions normal outliers --minimum 96 --out "$stage/int8-heldout.csv"
"$p" -m "$sddmm.sparse_sddmm_int8_pitch_bench" --matrices "$matrix"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --features 79 128 257 --seeds 13 83 --dtypes fp16 bf16 --out "$stage/pitch-primary.csv"
"$p" -m "$sddmm.sparse_sddmm_int8_pitch_bench" --matrices "$matrix"/{bcsstk17.tar.gz,ca-GrQc.txt.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz} \
  --features 17 127 513 --seeds 101 --dtypes bf16 --minimum 96 --distributions normal outliers --out "$stage/pitch-heldout.csv"
"$p" -m "$sddmm.sparse_sddmm_int8_pitch_bench" --matrices "$matrix"/{bcsstk17.tar.gz,email-Eu-core.txt.gz} \
  --features 79 257 --seeds 13 83 --fused-tight-control --out "$stage/pitch-tight.csv"
"$p" -m "$sddmm.sparse_sddmm_column_mapping_bench" \
  --matrices "$matrix"/{bcsstk17.tar.gz,wiki-Vote.txt.gz,email-Eu-core.txt.gz,cage12.tar.gz} \
  --features 32 79 128 --seeds 37 53 --minimum 64 --out "$stage/bitmap-primary.csv"
"$p" -m "$sddmm.sparse_sddmm_column_mapping_bench" \
  --matrices "$matrix"/{bcsstk17.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz,ca-GrQc.txt.gz} \
  --features 17 79 257 --seeds 79 101 --minimum 96 --out "$stage/bitmap-heldout.csv"
"$p" -m "$spmm.sparse_spmm_natural_bench" --matrices "$matrix"/{p2p-Gnutella08.txt.gz,ca-GrQc.txt.gz,email-Eu-core.txt.gz,bcsstk17.tar.gz,wiki-Vote.txt.gz} \
  --widths 1 2 3 4 5 6 7 8 --seeds 173 277 --compare-exact-width --calls 48 --order-seed 4201 --out "$stage/csr-exact.csv"
"$p" -m "$weight.sparse_weight_residual_delta_bench" --rows 1024 --k 1024 --density .5 \
  --widths 4 8 16 32 --compare-rows --seeds 47 53 79 --out "$stage/residual-small.csv"
"$p" -m "$weight.sparse_weight_residual_delta_bench" --rows 4096 --k 4096 --density .5 \
  --widths 4 8 16 32 --compare-rows --seeds 47 53 79 --out "$stage/residual-large.csv"
"$p" -m "$ieee" --library "$stage/cutlass-ieee.so" --dtypes fp16 bf16 \
  --methods triton-policy cutlass-pitched triton-pitched-masked triton-pitched-policy \
  --distribution normal --seeds 19 47 --order-seed 321 --calls 32 --shapes 9x4097x3073 12x6145x3073 \
  14x6146x3075 12x6144x3073 24x4096x4096 --out "$stage/ieee-interior.csv"
"$p" -m "$ieee" --library "$stage/cutlass-ieee.so" --dtypes fp16 bf16 \
  --methods triton-policy triton-32x16-w2 triton-64x16-w2 triton-32x32x16-w4 \
  --shapes 6x3072x192 17x3583x256 17x3584x256 21x4351x255 21x4351x256 39x6145x496 64x12288x511 \
  --seeds 107 131 --distribution uniform --calls 48 --order-seed 671 --out "$stage/ieee-short.csv"
```

## Repeated producer timing and Nsight profiles

```bash
bench="$sddmm.sparse_sddmm_producer_bench"
"$p" -m "$bench" --matrices "$matrix/bcsstk17.tar.gz" --widths 79 257 --seeds 17 83 \
  --dtypes bf16 fp16 --minimum 64 --out "$stage/producer-repeat.csv"
nsys=${NSYS:-/usr/local/cuda/bin/nsys}
for producer in gemm spmm; do
  if [[ "$producer" == gemm ]]; then width=257; geometry=e4w1; else width=79; geometry=e8w4; fi
  for layout in contiguous pitched copy; do
    profile="$stage/$producer-$layout"
    "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
      --capture-range-end=stop --cuda-graph-trace=node -o "$profile" "$p" -m "$bench" \
      --matrices "$matrix/bcsstk17.tar.gz" --widths "$width" --dtypes bf16 --seeds 17 \
      --producers "$producer" --profile "$layout-$geometry"
    "$nsys" stats --report cuda_gpu_kern_sum --format csv --output "$profile" "$profile.nsys-rep"
  done
done
```

## IEEE CTA grid order

```bash
cta=torch_gpu_optimization.linear.benchmarks.linear_ieee_cta_order_bench
"$p" -m "$cta" --check-mapping
"$p" -m "$cta" --shapes 12x6145x3073 32x4096x4096 12x4353x384 \
  --dtypes fp16 bf16 --seeds 19 47 --out "$stage/ieee-cta.csv"
```

## Repeated width-512 INT8 timing

```bash
"$p" -m "$sddmm.sparse_sddmm_int8_bench" --matrices "$matrix/bcsstk17.tar.gz" \
  --features 512 --seeds 13 83 --dtypes fp16 bf16 --minimum 64 --out "$stage/int8-repeat.csv"
```

## SM89 CSR dispatch

Run on the PR revision with the dispatch change.

```bash
"$p" -m torch_gpu_optimization.sparse.spmm.checks.sparse_spmm_natural_check
"$p" -m "$spmm.sparse_spmm_natural_bench" \
  --matrices "$matrix"/{p2p-Gnutella08.txt.gz,ca-GrQc.txt.gz,email-Eu-core.txt.gz,bcsstk17.tar.gz,wiki-Vote.txt.gz} \
  --widths 1 2 3 4 --seeds 173 277 --compare-narrow --compare-exact-width --calls 48 \
  --order-seed 4477 --out "$stage/csr-ada-dispatch.csv"
```

## Q/K projection

Use `main` revision `9c312a6` or the PR head for the Q/K projection benchmark.

```bash
bench="$sddmm.sparse_sddmm_projection_bench"
"$p" -m "$sddmm.sparse_qk_projection_check"
"$p" -m "$bench" --matrices "$matrix"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --widths 79 257 --reductions 128 512 --seeds 43 83 --dtypes bf16 fp16 --minimum 64 \
  --out "$stage/qk-primary.csv"
"$p" -m "$bench" --matrices "$matrix"/{bcsstk17.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz} \
  --widths 17 127 383 --seeds 101 --dtypes bf16 --minimum 96 --reductions 192 \
  --out "$stage/qk-heldout.csv"
for method in two batch fused; do
  profile="$stage/qk-shared-$method"
  "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-graph-trace=node -o "$profile" "$p" -m "$bench" \
    --matrices "$matrix/bcsstk17.tar.gz" --widths 79 --dtypes bf16 --seeds 43 --reductions 192 \
    --families shared --profile "$method-a16-e8w4"
  "$nsys" stats --report cuda_gpu_kern_sum --format csv --output "$profile" "$profile.nsys-rep"
done
```
