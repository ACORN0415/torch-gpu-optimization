# Reproduce the RTX 4090 CSR attention follow-up

Run from the repository root with the [source environment](../../../README.md#repository-layout). The benchmark source is `da87cffcec7f741097eae448823c187617a0242e`.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
stage="$PWD/results/local/rtx4090-csr-attention"
matrix="$stage/matrices"
mkdir -p "$matrix"
python=.venv/bin/python
"$python" -m pip install 'numpy==2.2.6' 'scipy==1.15.3'
curl -fLsS https://sparse.tamu.edu/MM/HB/bcsstk17.tar.gz -o "$matrix/bcsstk17.tar.gz"
for name in email-Eu-core wiki-Vote ca-AstroPh ca-GrQc; do
  curl -fLsS "https://snap.stanford.edu/data/$name.txt.gz" -o "$matrix/$name.txt.gz"
done
(cd "$matrix" && sha256sum -c ../../../rtx4090/csr-attention-followup/fixtures.sha256)
```

[SuiteSparse Matrix Collection](https://sparse.tamu.edu/HB/bcsstk17) · [Stanford SNAP datasets](https://snap.stanford.edu/data/)

## Correctness and timing sweeps

```bash
bench=torch_gpu_optimization.sparse.attention.benchmarks
run() {
  local module=$2
  shift 2
  "$python" -u -m "$bench.$module" "$@"
}
run check sparse_attention_pitch_check
run short-qk sparse_attention_short_qk_bench --sizes 2048 \
  --matrices "$matrix"/{email-Eu-core.txt.gz,wiki-Vote.txt.gz,ca-AstroPh.txt.gz} \
  --widths 33 79 --seeds 57 83 --out "$stage/short-qk.csv"
run short-qk-heldout sparse_attention_short_qk_bench --sizes 1024 --matrices "$matrix/ca-AstroPh.txt.gz" \
  --widths 33 79 --seeds 101 --out "$stage/short-qk-heldout.csv"
run grid-public sparse_attention_grid_order_bench --matrices "$matrix"/{email-Eu-core.txt.gz,wiki-Vote.txt.gz,bcsstk17.tar.gz} \
  --widths 17 33 --value-widths 32 --seeds 57 83 --warps 2 4 --pitched --out "$stage/grid-public.csv"
run grid-synthetic sparse_attention_grid_order_bench --synthetic 2176 --long-rows 0 17 68 --degrees 96 257 513 --mix-degrees \
  --widths 17 33 --value-widths 32 --seeds 57 83 --warps 2 4 --pitched --out "$stage/grid-synthetic.csv"
run long-public sparse_attention_long_row_bench --matrices "$matrix"/{ca-AstroPh.txt.gz,wiki-Vote.txt.gz,email-Eu-core.txt.gz} \
  --widths 17 33 79 128 --value-widths 32 --seeds 57 83 --pitched --out "$stage/long-public.csv"
run long-mixed sparse_attention_long_row_bench --synthetic 2048 --degree 513 --widths 33 79 128 \
  --value-widths 32 --seeds 83 --dispatch both --pitched --out "$stage/long-mixed.csv"
run peel-primary sparse_attention_qk_peel_bench --out "$stage/peel-primary.csv"
for tile in 64 128; do
  keys=57
  if [[ "$tile" == 128 ]]; then keys=121; fi
  run "peel-$tile" sparse_attention_qk_peel_bench --size 3072 --key-tile "$tile" --window-keys "$keys" \
    --widths 17 65 96 --value-width 31 --output-dtype bf16 --seeds 101 --out "$stage/peel-$tile.csv"
done
run pitched-qk sparse_attention_projection_bench --matrices "$matrix"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --widths 79 127 --value-widths 64 --seeds 57 83 --out "$stage/pitched-qk.csv"
run packed-qkv-synthetic sparse_attention_projection_bench --synthetic 512 2048 --widths 32 79 \
  --value-widths 32 65 --seeds 57 83 --qk-tiles 32 --minimum 96 --project-values --out "$stage/packed-qkv-synthetic.csv"
run packed-qkv-public sparse_attention_projection_bench --matrices "$matrix"/{email-Eu-core.txt.gz,ca-GrQc.txt.gz,wiki-Vote.txt.gz} \
  --widths 32 79 --value-widths 32 65 --seeds 57 83 --qk-tiles 32 --minimum 96 --project-values --out "$stage/packed-qkv-public.csv"
run qkv-alignment sparse_attention_qkv_layout_bench --matrices "$matrix"/{email-Eu-core.txt.gz,ca-GrQc.txt.gz,wiki-Vote.txt.gz} \
  --out "$stage/qkv-alignment.csv"
run qkv-reduced-diagnostic sparse_attention_qkv_layout_bench --sizes 512 --widths 79 --value-widths 19 --seeds 57 \
  --allow-reduced-precision --out "$stage/qkv-reduced-diagnostic.csv"
```

## Nsight Systems profiles

```bash
nsys=${NSYS:-/usr/local/cuda/bin/nsys}
p=$python
mkdir -p "$stage/profile"
profile() {
  local label=$1
  local module=$2
  shift 2
  path="$stage/profile/$label"
  "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-graph-trace=node -o "$path" "$p" -m "$bench.$module" "$@" > "$path.log" 2>&1
  code=$?
  if [[ "$code" == 0 ]]; then
    "$nsys" stats --report cuda_gpu_kern_sum --format csv --output "$path" "$path.nsys-rep" >> "$path.log" 2>&1
    code=$?
  fi
  return "$code"
}
"$p" -m "$bench.sparse_attention_projection_bench" --synthetic 4096 --widths 79 127 \
  --value-widths 64 --seeds 57 83 --qk-tiles 32 --out "$stage/pitched-qk-mixed.csv"
for mode in shared-16 short-32 short-64; do
  profile "short-$mode" sparse_attention_short_qk_bench --matrices "$matrix/ca-AstroPh.txt.gz" \
    --widths 79 --seeds 83 --dispatch mixed --profile "$mode"
done
for mode in identity heavy-256; do
  profile "grid-$mode" sparse_attention_grid_order_bench --matrices "$matrix/wiki-Vote.txt.gz" \
    --widths 17 --value-widths 32 --seeds 57 --warps 2 --pitched --profile "$mode"
done
for mode in packed-qkv-copy-v packed-qkv-direct; do
  profile "qkv-$mode" sparse_attention_projection_bench --synthetic 2048 --widths 79 \
    --value-widths 65 --seeds 83 --qk-tiles 32 --minimum 96 --project-values --profile "$mode-k32-mixed"
done
```
