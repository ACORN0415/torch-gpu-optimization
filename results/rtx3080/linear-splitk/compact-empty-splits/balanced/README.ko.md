# 크기를 균등하게 나눈 연속 Split-K 분할

[English](README.md)

`balanced_splits=True`는 연속된 K 타일을 분할별로 최대 하나만 차이 나게 배정합니다. K 타일 B개를 S개로 나누면 앞쪽 B mod S개 분할이 타일을 하나씩 더 받습니다. `compact_splits=True`와 함께 켜면 양수 K에서 min(B,S)개만 실행합니다. 기존 올림 방식은 활성 분할 수가 더 적을 수 있습니다. 합산 폭은 유지되지만, 분할 경계가 달라지면 FP32 누산의 묶음도 달라집니다.

같은 FP16 입력, 출력 재사용, 32×64×32 타일, 행 그룹 4로 비교했습니다. 세 시드, 라운드당 50회 재생, 9라운드의 교차 측정입니다. 표는 CUDA Graph 중앙값(µs)입니다. 균등 분할은 반올림한 FP64 기준 허용 오차를 만족했고, 입력 변경 후 각 경로의 Graph 출력은 해당 eager 출력과 일치했습니다. FP16·BF16, 빈 K, 호출자 작업공간과 융합 epilogue도 확인했습니다.

129×1025×2049에서 33개를 쓰는 압축 올림 방식이 64개를 쓰는 균등 방식보다 빨랐습니다. 작업공간은 17,453,700 → 33,849,600바이트로 늘었습니다. Nsight에서 GEMM 중앙값은 46.60 → 67.01 µs, 합산은 29.19 → 53.21 µs였습니다. 균등 분할은 선택 사항입니다. 소스 커밋은 `abae291`입니다.

## 측정 결과

| M × N × K | 분할 수 | 기존 | 압축 올림 분할 | 압축 균등 분할 | 활성 분할 올림 → 균등 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65 × 2049 × 65 | 64 | 105.70 | 12.37 | 12.10 | 3 → 3 |
| 65 × 129 × 513 | 16 | 9.83 | 9.83 | 10.10 | 9 → 16 |
| 129 × 1025 × 257 | 16 | 29.51 | 17.08 | 17.14 | 9 → 9 |
| 129 × 1025 × 960 | 8 | 17.39 | 17.31 | 17.14 | 8 → 8 |
| 129 × 1025 × 2048 | 64 | 111.96 | 112.05 | 112.84 | 64 → 64 |
| 129 × 1025 × 2049 | 64 | 123.54 | 76.29 | 119.52 | 33 → 64 |

## 재현 명령

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --balanced-sweep --seed "$seed" --out "seed-$seed.csv"
done
for mode in compact balanced; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --profile "$mode" --profile-uneven
done
```
