# 패딩된 GEMM 출력에 GELU 융합

[English](README.md)

단일 분할은 GEMM에서, Split-K는 합산 커널에서 FP32 결과를 출력 dtype으로 반올림한 뒤 GELU를 적용하고 정렬된 행 간격에 저장합니다. 분리 실행의 중간 반올림 순서를 유지합니다.

벤치마크는 FP16·tanh GELU를 사용합니다. 대조군은 `aten.gelu.out`으로 패딩된 중간 버퍼에 쓰는 별도 커널을 실행하며, 융합 경로는 GEMM 또는 합산에서 그 값을 계산합니다. 두 경우의 후속 GEMM과 출력 버퍼는 같습니다. CSV의 `copy`는 별도 GELU, `direct`는 융합 GELU입니다. 가중치와 부분 합산 작업공간은 중간 버퍼 바이트에서 제외합니다. 독립 시드 3개, 50회 Graph 재생 배치 9라운드입니다. 중간 및 최종 출력을 확인했고 입력을 변경한 뒤에도 기준값을 다시 계산했습니다. 별도 검증은 BF16, GELU 두 형태, 홀수·빈 차원과 패딩 경계를 포함합니다.

표는 Graph 중앙값(µs)입니다. 65행 Nsight에서 첫 분할 1의 호출은 3→2개, 분할 4에서는 4→3개였습니다. 기본 호출은 GELU를 적용하지 않습니다. 소스 커밋은 `f5bae68`입니다.

## 측정 결과

| 행 수 | 첫 층 분할 수 | 별도 GELU | 융합 GELU |
| --- | ---: | ---: | ---: |
| 65 | 1 | 25.17 | 23.37 |
| 65 | 4 | 27.79 | 24.97 |
| 129 | 1 | 86.55 | 80.45 |
| 129 | 4 | 85.85 | 83.05 |

## 재현 명령

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --gelu --seed "$seed" --out "seed-$seed.csv"
done
for splits in 1 4; do
  for mode in copy direct; do
    nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --gelu --profile "$mode" --profile-splits "$splits"
  done
done
```
