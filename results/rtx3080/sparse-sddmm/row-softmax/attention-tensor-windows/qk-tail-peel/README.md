# Mask only the partial QK feature tile in Tensor Core attention windows

[한국어](README.ko.md)

The optional `sampled_csr_attention_hybrid(..., peel_qk=True)` removes the feature bound from full Tensor Core QK tiles and keeps it on the final partial tile. Key validity is checked in every tile. The option activates only when there is at least one complete feature tile, a nonzero tail, and both Q/K row strides are multiples of eight elements. The default and the SIMT remainder retain the existing scheduling. Allocation and CSR plan storage are identical for both modes.

## RTX 3080 comparison

The synthetic fixtures alternate eligible dense 16-row windows and irregular SIMT rows. Q/K are BF16 views of one aligned buffer, and V is BF16. The primary fixture uses 4,096 rows, 32-key windows and FP32 output. The holdout uses 3,072 rows, 57 or 121 valid keys in 64- or 128-key tiles, V width 31, and BF16 output. Both modes run each exact configuration, including the same feature tile and split or mixed launch option. Each graph captures 32 calls, and 11 shuffled rounds are measured.

| Fixture | Active comparisons | Peeled faster | Median paired latency reduction |
|---|---:|---:|---:|
| 32 keys, primary | 32 | 25 | 2.93% |
| 64-key tile, holdout | 10 | 9 | 6.86% |
| 128-key tile, holdout | 10 | 9 | 13.42% |

The remaining 20 comparisons are controls where peeling does not activate. The primary comparison shows materially different absolute latencies across conditions on the shared GPU. Some matched conditions regressed, including Q/K feature width 127 with QK tile 64 and separate launches in one seed. The default stays disabled. [Primary samples](primary.csv) · [64-key holdout](heldout-64.csv) · [128-key holdout](heldout-128.csv)

The two modes agree bit for bit for every output before and after changed-input graph replay. Sampled rows also pass the FP64 reference. The separate GPU check validates padded key IDs, offset feature views and nonfinite padding. Independent review covered disparate strides, unaligned base pointers, empty rows and features below, equal to and above the tile. [GPU regression check](check.log)

## Repeat and Nsight Systems

A repeat on the 32-key fixture used new seeds 29, 61 and 103, widths 79 and 127, and QK tiles 32 and 64. Peeling was faster in 19 of 24 matched conditions, with a median reduction of 5.85%. Width 79, tile 64, mixed launch had a median paired reduction of 12.63%, while width 79, tile 32, mixed launch had a median regression of 0.76%. At width 127 with tile 64 and separate launches, the repeat favored peeling by 9.36% median. The reversal from one primary seed makes the shared-device results sensitivity evidence for this option. [Repeat samples](repeat.csv) · [Repeat GPU telemetry](repeat-telemetry.csv)

At fixed width 79, tile 64, the mixed kernel median was 10.40→8.32 µs. For width 127, tile 32 and split launches, the Tensor Core kernel median was 4.74→3.97 µs. The SIMT median in the same separate captures was 6.43→6.72 µs. Each trace contains 128 calls per kernel, and some contain long outliers. These names and medians are kernel-level observations. [Mixed baseline](79-mixed-base-kernel.csv) · [Mixed peeled](79-mixed-peel-kernel.csv) · [Split baseline](127-split-base-kernel.csv) · [Split peeled](127-split-peel-kernel.csv)

## Reproduce

```bash
export PYTHONPATH="$PWD/src"
bench=torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_qk_peel_bench
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check
python -m "$bench" --out primary.csv
python -m "$bench" --size 3072 --key-tile 64 --window-keys 57 --widths 17 65 96 --value-width 31 \
  --output-dtype bf16 --seeds 101 --out heldout-64.csv
python -m "$bench" --size 3072 --key-tile 128 --window-keys 121 --widths 17 65 96 --value-width 31 \
  --output-dtype bf16 --seeds 101 --out heldout-128.csv
python -m "$bench" --widths 79 127 --tiles 32 64 --seeds 29 61 103 --out repeat.csv
for mode in base peel; do
  for shape in 79:64:mixed 127:32:split; do
    IFS=: read -r width tile dispatch <<< "$shape"
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
      --cuda-graph-trace=node --sample=none -o "$width-$dispatch-$mode" python -m "$bench" \
      --widths "$width" --tiles "$tile" --seeds 57 --dispatch "$dispatch" --profile "$mode"
    nsys stats --report cuda_gpu_kern_sum --format csv "$width-$dispatch-$mode.nsys-rep"
  done
done
```

[Environment](environment.txt)
