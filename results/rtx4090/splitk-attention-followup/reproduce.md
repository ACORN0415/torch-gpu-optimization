# Reproduce the RTX 4090 follow-up

Run from the repository root with the [PyTorch and Triton environment](../../../README.md#reproduce-the-benchmark). The measured source revision is `b777e2bab53a58d45298a8b251d5faccaeef7594`. Set `CUDA_HOME` and `NSYS` if the tools live outside the defaults below.

```bash
python=.venv/bin/python
out=results/local/rtx4090-splitk-attention
cuda=${CUDA_HOME:-/usr/local/cuda}
nsys=${NSYS:-"$cuda/bin/nsys"}
mkdir -p "$out/cutlass"
"$python" -m pip install 'numpy==2.2.6' 'scipy==1.15.3'

curl -fLsS https://codeload.github.com/NVIDIA/cutlass/tar.gz/afa1772203677c5118fcd82537a9c8fefbcc7008 |
  tar xz --strip-components=1 -C "$out/cutlass"
"$cuda/bin/nvcc" -std=c++17 -O3 -arch=sm_89 --expt-relaxed-constexpr -Xcompiler=-fPIC \
  -shared -I"$out/cutlass/include" tools/cutlass_linear_compare.cu -o "$out/cutlass-linear.so"

curl -fLsS https://sparse.tamu.edu/MM/HB/bcsstk17.tar.gz -o "$out/bcsstk17.tar.gz"
sha256sum "$out/bcsstk17.tar.gz"
```

The downloaded Matrix Market archive had SHA-256 `70657d5cab62f2947e861842013aff43e380bd37205701978016e30412d054e6`. The attention workloads use its sparsity pattern with generated Q, K and V tensors. [SuiteSparse Matrix Collection](https://sparse.tamu.edu/HB/bcsstk17)

```bash
for phase in 1 2 3; do
  for study in balanced single narrow; do
    run="$out/$study/run-$phase"
    mkdir -p "$run"
    "$python" linear_compact_splits_bench.py "--$study-sweep" --seed "$phase" --out "$run/latency.csv"
  done
  for study in cutlass stream-tiles tail-tiles; do
    run="$out/$study/run-$phase"
    mkdir -p "$run"
    options=()
    if [[ "$study" != cutlass ]]; then options+=("--$study"); fi
    "$python" cutlass_linear_compare_bench.py "${options[@]}" --library "$out/cutlass-linear.so" \
      --seed "$phase" --out "$run/latency.csv"
  done

  attention=(sparse_row_softmax_bench.py --value-dtype bf16 --phase "$phase")
  real_mask=(--matrix "$out/bcsstk17.tar.gz" --window-key-tile 128 --window-adaptive-keys)
  "$python" "${attention[@]}" --compare-output hybrid-window-one-w2 --window-fixture mixed \
    --value-width 67 --out "$out/bf16-mixed/run-$phase"
  "$python" "${attention[@]}" --compare-output hybrid-window-attention --window-fixture clustered \
    --out "$out/bf16-clustered/run-$phase"
  "$python" "${attention[@]}" --compare-output hybrid-window-one-w2 "${real_mask[@]}" \
    --out "$out/bf16-bcsstk17/run-$phase"
  "$python" "${attention[@]}" --window-qk-sweep --window-fixture mixed \
    --value-width 67 --out "$out/qk-mixed/run-$phase"
  "$python" "${attention[@]}" --window-qk-sweep --window-fixture variable-keys \
    --window-key-tile 128 --window-adaptive-keys --window-feature-width 93 --out "$out/qk-variable/run-$phase"
  "$python" "${attention[@]}" --window-qk-sweep "${real_mask[@]}" --out "$out/qk-bcsstk17/run-$phase"
done
```

```bash
"$python" -c 'from linear_splitk_bench import check_edges, check_tail_edges, check_stream_edges; check_edges(); check_tail_edges(); check_stream_edges()'
"$python" -c 'import torch; from sparse_row_softmax_bench import check_attention_windows, check_attention_window_output; torch.manual_seed(812); check_attention_windows(); check_attention_window_output()'

for spec in single:compact single:single stream:triton-streamk-64x3 tail:triton-tail-64x2 bf16:direct-bf16-output bf16:cast-bf16-output; do
  study=${spec%:*}
  method=${spec#*:}
  profile="$out/$study-$method"
  graph_args=()
  case "$study" in
    single) args=(linear_compact_splits_bench.py --single-sweep --profile "$method");;
    stream|tail) args=(cutlass_linear_compare_bench.py "--$study-tiles" --case 1 --profile "$method" --library "$out/cutlass-linear.so");;
    bf16)
      args=(sparse_row_softmax_bench.py --compare-output hybrid-window-one-w2 --window-fixture mixed
        --value-dtype bf16 --value-width 67 --phase 1 --profile-clock graph-gpu --profile "$method" --out "$profile-data")
      graph_args=(--cuda-graph-trace=node);;
  esac
  "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop "${graph_args[@]}" -o "$profile" "$python" "${args[@]}"
  "$nsys" stats --report cuda_gpu_kern_sum --format csv --output "$profile" "$profile.nsys-rep"
done
```
