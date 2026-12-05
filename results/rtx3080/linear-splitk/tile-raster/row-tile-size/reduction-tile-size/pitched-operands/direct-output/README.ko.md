# 선형층 사이에서 패딩된 출력을 직접 기록

[English](README.md)

단일 분할은 출력의 물리적 행 간격을 사용해 바로 기록합니다. 여러 분할은 기존의 연속 FP32 작업공간에 부분값을 저장하고 합산 결과를 대상 행 간격에 맞춰 씁니다. 논리 출력과 두 연산 사이 FP16 반올림을 유지하며, 출력이 입력 저장공간과 겹치면 거부합니다.

사전 패킹 가중치와 준비된 버퍼로 두 FP16 선형층을 비교했습니다. 복사 경로는 연속 중간값을 정렬 버퍼로 복사하며, 직접 경로는 정렬 버퍼를 처음부터 씁니다. 연속 대조군은 패딩하지 않고 두 번째 연산에 넘깁니다. 첫 번째 GEMM은 분할 1 또는 4, 두 번째 GEMM은 분할 1입니다. 두 층 모두 완전한 K 타일 최적화와 행 그룹 4를 적용했고, 65행은 32×64×32, 129행은 64×64×32 타일입니다. NaN 패딩이 유지되는지와 입력을 바꾼 Graph 재생을 확인했습니다. 별도 테스트는 BF16, 0이 아닌 오프셋, 빈 차원과 별칭·stride 검사도 포함합니다.

표는 독립 시드 3개에서 각각 50회 재생 배치를 9라운드 측정한 Graph 중앙값(µs)과 중간 버퍼 크기입니다. 중간 버퍼 바이트는 Split-K 작업공간·가중치·Graph 할당을 제외하며 프로세스 피크를 나타내지 않습니다. Nsight의 두 비교에서 복사 커널이 한 개 사라졌습니다. 129행·첫 분할 4는 85.22 → 82.76 µs, 중간 버퍼 1,090,050 → 561,408바이트였습니다. 소스 커밋은 `2c50c8b`입니다.

- [GELU 융합](gelu/README.ko.md)
- [잔차 융합](residual/README.ko.md)
- [bias를 포함한 MLP](bias-mlp/README.ko.md)

## 측정 결과

| M, K → H → N | 첫 층 분할 수 | 연속 | 복사 | 직접 | 복사 경로 중간 바이트 | 직접 경로 중간 바이트 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 65, 257 → 1025 → 2049 | 1 | 30.02 | 24.60 | 23.53 | 283010 | 149760 |
| 65, 257 → 1025 → 2049 | 4 | 33.08 | 27.28 | 25.35 | 283010 | 149760 |
| 129, 513 → 2049 → 4096 | 1 | 104.28 | 86.36 | 84.93 | 1090050 | 561408 |
| 129, 513 → 2049 → 4096 | 4 | 105.14 | 85.22 | 82.76 | 1090050 | 561408 |

## 재현 명령

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --seed "$seed" --out "seed-$seed.csv"
done
for splits in 1 4; do
  for mode in copy direct; do
    nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --profile "$mode" --profile-splits "$splits"
  done
done
```
