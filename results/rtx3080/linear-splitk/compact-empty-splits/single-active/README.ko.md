# 활성 Split-K 분할 하나를 출력에 직접 쓰기

[English](README.md)

양수 K 전체가 K 타일 하나에 들어가는 경우, `direct_single_split=True`로 요청한 분할 수가 여러 개여도 임시 작업공간과 합산 커널을 생략할 수 있습니다. GEMM이 bias·GELU·잔차를 기존 합산과 같은 순서로 적용하여 출력에 직접 씁니다. 합산에서 양의 0을 더한 경우와 동일하게 0의 부호를 맞춥니다. 호출자가 작업공간을 제공하면 기존 연산이 해당 버퍼를 채웁니다. K 타일이 두 개 이상 필요하면 선택한 기존 분할 스케줄을 유지합니다.

같은 FP16 입력, 사전 할당 출력, 32×64×32 타일과 행 그룹 4로 비교했습니다. 처음부터 분할 1로 요청한 실행도 대조군에 포함했습니다. 세 독립 시드에서 50회 CUDA Graph 재생을 한 배치로 묶어 9라운드씩 교차 측정했습니다. BF16, 부호 있는 0의 비트 패턴, 완전·부분 K 타일, bias·GELU·잔차, 출력 패딩, 호출자 작업공간 폴백을 추가 확인했습니다.

RTX 3080, 드라이버 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. 소스 커밋은 `dee5d99`입니다.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --single-sweep --seed "$seed" --out "seed-$seed.csv"
done
for mode in compact single; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --single-sweep --profile "$mode"
done
```

## 측정 결과

CUDA Graph 지연 시간 중앙값(µs)입니다.

| M × N × K | 요청 분할 | 기존 | 압축 | 직접 저장 | 분할 1 |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 17 | 64 | 103.94 | 10.50 | 9.20 | 8.81 |
| 129 × 1025 × 31 | 16 | 27.14 | 10.59 | 9.40 | 9.40 |
| 129 × 1025 × 32 | 16 | 27.36 | 9.75 | 8.66 | 8.62 |
| 129 × 1025 × 33 | 16 | 27.50 | 10.46 | 9.71 | 9.34 |

Nsight의 129×1025×31 사례에서 압축 경로는 GEMM과 합산 커널을 각각 한 번 실행했고 직접 저장은 GEMM 한 번만 실행했습니다. 논리 FP32 작업공간은 528,900바이트에서 0바이트가 됐습니다. 이 경로는 선택 사항입니다.
