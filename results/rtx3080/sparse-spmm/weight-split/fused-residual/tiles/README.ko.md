# 융합 잔차의 RHS 및 K 타일 튜닝

[English](README.md)

각 Graph는 같은 준비된 cuSPARSELt 곱과 부호 없는 16비트 열 인덱스를 사용하는 융합 잔차를 실행합니다. 타일은 (K 타일당 원소 수, 타일당 RHS 채널 수, 워프 수)로 기록합니다. 실제 너비가 설정한 RHS 타일보다 작으면 CSV에 표시된 유효 너비를 사용합니다. 유효 설정이 같은 중복 조합은 제거했습니다.

4096², 시드 1에서 후보를 고른 뒤 1024², 3072², 4096²의 시드 2와 3에서 확인했습니다. Graph마다 10회 워밍업 후 50회 재생을 무작위 순서로 7번 측정해 CUDA 이벤트 시간 중앙값을 구했습니다. 표는 두 독립 확인 실행의 중앙값입니다. 각 행렬 원소는 독립적으로 0.5의 확률로 남깁니다. 각 후보를 FP64에서 반올림한 기준값과 비교한 뒤, 캡처한 RHS를 제자리에서 갱신하고 밀집 경로를 포함한 재생 출력을 검사했습니다. 별도 테스트는 홀수 너비 꼬리와 stride가 있는 버퍼도 검사합니다.

| 가중치 | RHS 너비 | 기본 융합 (µs) | 후보 융합 (µs) | 밀집 (µs) |
|---|---:|---:|---:|---:|
| 1024² | 8 | 22.13 | 21.65 | 9.71 |
| 1024² | 32 | 21.60 | 21.56 | 9.35 |
| 1024² | 64 | 25.02 | 22.87 | 12.51 |
| 1024² | 128 | 31.45 | 27.63 | 15.42 |
| 3072² | 8 | 57.29 | 51.34 | 32.09 |
| 3072² | 32 | 64.78 | 62.04 | 35.91 |
| 3072² | 64 | 87.54 | 76.44 | 87.40 |
| 3072² | 128 | 134.77 | 122.57 | 87.65 |
| 4096² | 8 | 80.93 | 70.99 | 59.10 |
| 4096² | 32 | 95.51 | 90.35 | 58.45 |
| 4096² | 64 | 138.94 | 122.11 | 58.61 |
| 4096² | 128 | 235.09 | 204.45 | 156.53 |

RHS 너비 128에서 후보 (8, 64, 2)는 확인 실행 6회 모두 기본값보다 빨랐습니다. 3072², RHS 너비 64에서는 두 실행 모두 밀집 경로보다 빨랐습니다. 나머지 크기·너비 조합 11개에서는 중앙값 기준으로 밀집 경로가 빨랐습니다. 기본값은 유지하며, 측정한 후보는 명시적으로 선택할 수 있습니다. 타일을 바꿔도 준비된 가중치나 출력 저장공간의 크기는 달라지지 않습니다.

4096², RHS 128에서 Nsight Systems가 기록한 잔차 커널 시간 중앙값은 193.56 → 162.06 µs였습니다. cuSPARSELt 커널은 약 49.8 µs를 유지했고, 두 경로 모두 호출당 커널 2개를 실행했습니다.

실험 환경은 RTX 3080, 드라이버 610.88, Nsight Systems 2025.5.2입니다. PyTorch와 Triton 버전, 희소 백엔드는 각 CSV에 기록했습니다. 소스 커밋은 `302a932`입니다.

```sh
python -m torch_gpu_optimization.sparse.weights.checks.sparse_weight_residual_test
python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --out 4096-1.csv
for size in 1024 3072 4096; do
  for seed in 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --confirm --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o default \
  python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-tile 16 32 4
nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o tuned \
  python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-tile 8 64 2
```
