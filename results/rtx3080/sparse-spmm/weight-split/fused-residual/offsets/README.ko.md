# 융합 잔차 SpMM의 범위 검사형 32비트 오프셋

[English](README.md)

밀집 RHS와 출력 타일의 원소 오프셋을 부호 있는 32비트로 계산한 뒤 디바이스 포인터에 더합니다. Python 정수로 stride와 마지막으로 계산할 수 있는 타일 주소가 범위에 드는지 확인하며, 꼬리에서 마스크로 가린 채널도 검사합니다. 피연산자 하나라도 범위를 넘으면 기존 64비트 주소 계산을 사용합니다. CSR 원소 오프셋은 두 구현 모두 64비트입니다. 준비된 가중치 표현과 출력 크기도 같습니다.

같은 cuSPARSELt 곱과 같은 잔차 타일을 사용하는 전체 분할 경로를 비교합니다. FP16 값과 uint16 열 인덱스는 별도 배열에 저장합니다. [타일 실험](../tiles/README.ko.md)의 기본 설정과 확인 실험용 타일을 사용하며, 가중치 크기는 1024²와 4096², RHS 너비는 8, 32, 64, 128입니다. 독립 프로세스 세 개에서 각각 50회 CUDA Graph 재생을 한 묶음으로 무작위 순서로 7회 측정한 뒤, 프로세스별 중앙값의 중앙값을 구합니다. 프로파일러는 캡처 전에 피연산자가 요청한 32비트 경로의 조건을 충족하는지 확인합니다. 두 경로 모두 호출당 커널 2개를 사용합니다. Graph 측정은 Python 디스패치와 범위 검사를 제외합니다.

Eager 실행과 입력 변경 후 Graph 재생에서 각 배치와 주소 폭의 결과가 정확히 일치했습니다. 별도 테스트는 meta 텐서로 부호 있는 32비트 오프셋 경계를 검사하고, stride가 큰 실제 CUDA 단일 크기 차원의 뷰로 대규모 할당 없이 64비트 폴백을 확인합니다.

실험 환경은 RTX 3080, 드라이버 610.88, Nsight Systems 2025.5.2입니다. PyTorch와 Triton 버전, 구조화 백엔드는 CSV에 기록했습니다. 소스 커밋은 `163a767`입니다.

```sh
python -m torch_gpu_optimization.sparse.weights.checks.sparse_weight_residual_test
for size in 1024 4096; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --confirm --compare-offsets --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for width in 32 128; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none -o "wide-$width" \
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-width "$width" --profile-tile 8 64 2
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none -o "narrow-$width" \
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-width "$width" --profile-tile 8 64 2 --profile-narrow
done
```

## 결과

독립 프로세스 세 개의 중앙값입니다. 단위는 µs입니다.

| 크기 | RHS | 타일 | 64비트 | 32비트 | 32비트가 더 빠른 시드 수 |
|---|---:|---|---:|---:|---:|
| 1024² | 8 | (16, 8, 4) | 22.12 | 21.79 | 2/3 |
| 1024² | 8 | (32, 8, 4) | 21.20 | 21.38 | 2/3 |
| 1024² | 32 | (16, 32, 2) | 21.61 | 22.18 | 1/3 |
| 1024² | 32 | (16, 32, 4) | 21.98 | 21.98 | 2/3 |
| 1024² | 64 | (8, 64, 2) | 22.90 | 22.86 | 2/3 |
| 1024² | 64 | (16, 32, 4) | 25.25 | 25.17 | 1/3 |
| 1024² | 128 | (8, 64, 2) | 26.78 | 26.19 | 1/3 |
| 1024² | 128 | (16, 32, 4) | 30.54 | 30.64 | 0/3 |
| 4096² | 8 | (16, 8, 4) | 81.06 | 81.22 | 0/3 |
| 4096² | 8 | (32, 8, 4) | 69.82 | 69.88 | 1/3 |
| 4096² | 32 | (16, 32, 2) | 84.97 | 84.99 | 1/3 |
| 4096² | 32 | (16, 32, 4) | 89.97 | 90.19 | 1/3 |
| 4096² | 64 | (8, 64, 2) | 122.29 | 122.43 | 1/3 |
| 4096² | 64 | (16, 32, 4) | 141.00 | 140.88 | 2/3 |
| 4096² | 128 | (8, 64, 2) | 212.75 | 211.97 | 2/3 |
| 4096² | 128 | (16, 32, 4) | 240.44 | 242.57 | 2/3 |

세 시드 모두에서 빨라진 형태와 타일 조합은 없습니다. 16개 비교에서 지연시간 중앙값 변화는 2.21% 감소부터 2.65% 증가까지였습니다. 4096²의 프로파일링 타일에서 Nsight가 기록한 잔차 커널 중앙값은 RHS 32에서 46.97 → 47.59 µs, RHS 128에서 161.56 → 162.25 µs였습니다. 범위 검사와 32비트 커널은 실험용으로 사용할 수 있으며, 기본 경로는 64비트 오프셋을 사용합니다.
