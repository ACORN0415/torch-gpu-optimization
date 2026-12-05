# GEMM과 Split-K 합산에 잔차 연결 융합

[English](README.md)

잔차는 선형 출력 또는 GELU를 출력 dtype으로 반올림한 뒤 더합니다. 잔차와 출력 stride는 서로 달라도 됩니다. Split-K는 모든 부분합을 더한 뒤 잔차를 한 번 더합니다. 출력과 잔차의 저장공간 중첩은 거부하고 K=0이면 0에 잔차를 더한 결과를 냅니다.

FP16 연쇄 실험은 두 경로 모두 사전 패킹 가중치와 똑같은 융합 GELU 중간값을 사용합니다. 첫 층은 분할 1, 두 번째는 분할 1 또는 4이며 잔차와 최종 출력은 연속입니다. CSV의 `copy`는 같은 출력에서 별도 `torch.add`를, `direct`는 융합을 뜻합니다. 같은 중간 버퍼를 사용하며 세 시드에서 50회 Graph 재생 배치를 9라운드 비교했습니다. 입력을 변경한 뒤에도 정확히 일치했습니다. FP16·BF16, 서로 다른 패딩 stride, K=0, GELU 조합은 별도로 검증했습니다.

표는 Graph 중앙값(µs)입니다. 65행 Nsight에서 두 번째 층의 분할이 1이면 호출 3→2개, 분할이 4이면 4→3개였습니다. 소스 커밋은 `f1c4885`입니다.

## 측정 결과

| 행 수 | 후속 층 분할 수 | 별도 잔차 덧셈 | 융합 잔차 덧셈 |
| --- | ---: | ---: | ---: |
| 65 | 1 | 25.09 | 24.08 |
| 65 | 4 | 26.89 | 25.76 |
| 129 | 1 | 88.56 | 84.89 |
| 129 | 4 | 103.28 | 93.61 |

## 재현 명령

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --residual --seed "$seed" --out "seed-$seed.csv"
done
for splits in 1 4; do
  for mode in copy direct; do
    nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --residual --profile "$mode" --profile-splits "$splits"
  done
done
```
