# 비어 있는 Split-K 분할 생략

[English](README.md)

`compact_splits=True`는 실제로 K 타일을 맡는 앞쪽 분할만 실행합니다. 양수 K에서 분할당 타일 수는 `ceil(ceil(K / tile_k) / splits)`입니다. 작업공간의 첫 차원은 활성 분할 수이며, 합산 커널은 원래의 2의 거듭제곱 폭을 유지하고 생략한 위치를 0으로 읽습니다. K가 0인 경우에는 기존 빠른 경로를 사용하며, 별도로 전달한 작업공간도 원래 분할 수로 검증합니다.

같은 FP16 입력, 출력, 32×64×32 타일, 행 그룹 4와 요청 분할 수로 비교했습니다. 세 시드에서 50회 Graph 재생 배치를 9라운드 섞어 측정했습니다. FP64 반올림 기준과 비교했고, 입력 변경 후 두 경로의 출력을 정확히 비교했습니다. 추가 시험은 BF16, 호출자 작업공간, bias·GELU·잔차, 활성 분할 하나, K=0과 잘못된 버퍼 거부를 포함합니다.

표의 시간 단위는 µs입니다. Nsight의 65×2049×65 사례는 출력 타일 99개로, 두 경로 모두 커널 두 개를 실행하고 GEMM 격자의 분할 차원만 64에서 3으로 줄었습니다. 작업공간은 논리적 임시 버퍼의 바이트 수입니다. 옵션은 명시적으로 선택합니다. [균등 분할 후속 실험](balanced/README.ko.md)

## 측정 결과

| M × N × K | 요청 → 활성 | 기존 시간 | 압축 시간 | 기존 작업공간 바이트 | 압축 작업공간 바이트 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65 × 2049 × 65 | 64 → 3 | 105.45 | 12.04 | 34,095,360 | 1,598,220 |
| 129 × 1025 × 257 | 16 → 9 | 29.16 | 17.10 | 8,462,400 | 4,760,100 |
| 129 × 1025 × 2049 | 64 → 33 | 122.82 | 75.90 | 33,849,600 | 17,453,700 |
| 129 × 1025 × 2048 | 64 → 64 | 112.17 | 111.94 | 33,849,600 | 33,849,600 |

## 재현 명령

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --seed "$seed" --out "seed-$seed.csv"
done
for mode in full compact; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --profile "$mode"
done
```

[활성 분할 하나를 출력에 직접 쓰기](single-active/README.ko.md)

[Split-K 합산 폭 축소](narrow-reduce/README.ko.md)
