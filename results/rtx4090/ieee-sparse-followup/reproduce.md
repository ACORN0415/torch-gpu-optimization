# Reproduce the RTX 4090 IEEE linear and sparse benchmarks

The kernels are from `ad1323d3e98b5b177d5e721bb50e9559a2d77ba8`. Use the PR revision to include the updated one-grid FP64 reference check. Run from the repository root with the [source environment](../../../README.md#repository-layout).

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
p=.venv/bin/python
out="$PWD/results/local/rtx4090-ieee-sparse"
matrix="$out/matrices"
mkdir -p "$matrix"
"$p" -m pip install 'numpy==2.2.6' 'scipy==1.15.3'

curl -fLsS https://sparse.tamu.edu/MM/HB/bcsstk17.tar.gz -o "$matrix/bcsstk17.tar.gz"
curl -fLsS https://sparse.tamu.edu/MM/vanHeukelum/cage12.tar.gz -o "$matrix/cage12.tar.gz"
for name in email-Eu-core wiki-Vote ca-GrQc; do
  curl -fLsS "https://snap.stanford.edu/data/$name.txt.gz" -o "$matrix/$name.txt.gz"
done
(cd "$matrix" && sha256sum -c ../../../rtx4090/ieee-sparse-followup/fixtures.sha256)
```

[SuiteSparse Matrix Collection](https://sparse.tamu.edu/) · [Stanford SNAP datasets](https://snap.stanford.edu/data/)

## IEEE linear

```bash
linear=torch_gpu_optimization.linear
"$p" -m "$linear.checks.linear_ieee_check"
"$p" -m "$linear.benchmarks.linear_ieee_bench" --packed \
  --shapes 1x1024x1024 1x4096x4096 2x2049x1537 4x2048x2051 7x3072x1024 8x4096x4096 \
  9x4096x4096 17x1024x1024 32x4096x4096 64x2048x2048 --dtypes fp16 bf16 --seeds 1 2 3 \
  --out "$out/ieee-packed.csv"
"$p" -m "$linear.benchmarks.linear_ieee_bench" --packed \
  --shapes 1x4096x4096 4x2048x2051 8x4096x4096 9x4096x4096 17x1024x1024 \
  --dtypes fp16 bf16 --seeds 1 2 3 --order-seed 941 --out "$out/ieee-repeat.csv"
"$p" -m "$linear.benchmarks.linear_ieee_packed_schedule_bench" --out "$out/ieee-schedules.csv"
```

## Hybrid SDDMM and SpMM

```bash
prefix=torch_gpu_optimization.sparse
sddmm="$prefix.sddmm.benchmarks"
spmm="$prefix.spmm.benchmarks"
"$p" results/rtx3080/sparse-sddmm/row-order/check_adaptive.py
"$p" results/rtx3080/sparse-sddmm/tail-destinations/check.py --segment-destinations
"$p" results/rtx3080/sparse-sddmm/tile-tail-grid/check.py
"$p" results/rtx3080/sparse-spmm/row-window-hybrid/launch-binding/check.py

for dtype in fp16 bf16; do
  "$p" -m "$sddmm.sparse_sddmm_destination_bench" --matrix-dir "$matrix" --methods int32 compact segment \
    --fixtures mixed:4096 bcsstk17.tar.gz email-Eu-core.txt.gz wiki-Vote.txt.gz \
    --widths 79 128 257 --dtype "$dtype" --preparations 4 --out "$out/destinations-$dtype.csv"
  "$p" -m "$sddmm.sparse_sddmm_tile_tail_bench" --matrix-dir "$matrix" \
    --fixtures mixed:1024 bcsstk17.tar.gz --widths 256 512 1024 --dtype "$dtype" --out "$out/one-grid-$dtype.csv"
  "$p" -m "$spmm.sparse_spmm_launch_bind_bench" --matrix "$matrix/wiki-Vote.txt.gz" \
    --widths 67 137 --input-dtype "$dtype" --out "$out/spmm-launch-$dtype.csv"
done
for fixture in bcsstk17.tar.gz email-Eu-core.txt.gz wiki-Vote.txt.gz ca-GrQc.txt.gz; do
  name=${fixture%%.*}
  run=("$p" -m "$sddmm.sparse_sddmm_row_order_bench" --matrix "$matrix/$fixture" --adaptive-band --adaptive-rcm --widths 79 128)
  "${run[@]}" --out "$out/$name-separate.csv"
  "${run[@]}" --one-grid --order-seed 719 --out "$out/$name-one.csv"
done
"$p" -m "$spmm.sparse_spmm_suite" --matrix-dir "$matrix" --out "$out/spmm-suite" \
  --fixtures mixed-k bcsstk17.tar.gz ca-GrQc.txt.gz wiki-Vote.txt.gz --synthetic-shapes 1537x2048 \
  --widths 67 128 --dtypes fp16 bf16 --seeds 1 2 3 \
  --methods bucket-gather-w4-n64 bucket-prepared-w2-n64 csr cusparse-alg2 cusparse-alg3 cusparse-alg3-prepared
"$p" -m "$sddmm.sparse_sddmm_row_preparation_bench" --matrix-dir "$matrix" --repeats 5 --out "$out/adaptive-preparation.csv"
```

## Native BlockSmith

```bash
git clone https://github.com/CGCL-codes/BlockSmith.git "$out/blocksmith"
git -C "$out/blocksmith" checkout bf7348d0ba64b7b1eee8ac014a0ca4162b1d7717
(cd "$out/blocksmith" && SM=89 BUILD_TF32=0 NVCC=/usr/local/cuda/bin/nvcc bash scripts/build.sh)
"$p" -m "$prefix.spmm.native.blocksmith_reproduce" --checkout "$out/blocksmith" --matrix-dir "$matrix" \
  --fixtures bcsstk17.tar.gz email-Eu-core.txt.gz wiki-Vote.txt.gz cage12.tar.gz \
  --widths 128 32 --repeats 3 --out "$out/blocksmith-result"
```

[BlockSmith author source](https://github.com/CGCL-codes/BlockSmith/tree/bf7348d0ba64b7b1eee8ac014a0ca4162b1d7717)

## IEEE kernel profiles

```bash
nsys=${NSYS:-/usr/local/cuda/bin/nsys}
for method in fused-ieee packed-ieee; do
  profile="$out/$method"
  "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-graph-trace=node -o "$profile" "$p" \
    -m "$linear.benchmarks.linear_ieee_bench" --packed --shapes 1x4096x4096 --dtypes bf16 --seeds 1 --profile "$method"
  "$nsys" stats --report cuda_gpu_kern_sum --format csv --output "$profile" "$profile.nsys-rep"
done
```

## Matched CUTLASS SIMT

Use `main` revision `ec9d6d9` or the PR head for the matching benchmark and the revised SM86 selector.

```bash
git clone --branch v3.8.0 https://github.com/NVIDIA/cutlass.git "$out/cutlass-3.8"
test "$(git -C "$out/cutlass-3.8" rev-parse HEAD)" = afa1772203677c5118fcd82537a9c8fefbcc7008
mkdir -p "$out/cutlass-ieee"
lib="$out/cutlass-ieee/partials.so"
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_89 --shared -Xcompiler=-fPIC \
  -I"$out/cutlass-3.8/include" src/torch_gpu_optimization/linear/native/cutlass_ieee_partials.cu -o "$lib"
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_cutlass_bench
"$p" -m "$module" --library "$lib" --out "$out/cutlass-ieee/train.csv"
"$p" -m "$module" --library "$lib" --shapes 1x8192x4096 4x3073x2049 7x4096x3073 12x6145x3073 \
  16x8192x2048 24x4096x4096 64x2048x2048 --order-seed 203 --out "$out/cutlass-ieee/heldout.csv"
"$p" -m "$module" --library "$lib" --shapes 8x4096x4096 32x4096x4096 \
  --order-seed 719 --out "$out/cutlass-ieee/repeat.csv"
"$p" -m "$module" --library "$lib" --shapes 3x37x1 9x1024x1040 --dtypes bf16 --seeds 1 --rounds 3 \
  --out "$out/cutlass-ieee/edge.csv"
```
