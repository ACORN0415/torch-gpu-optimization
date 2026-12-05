# RTX 3080에서 GEMM의 K축 리덕션 타일 깊이

[English](README.md) · **한국어**

결정적 선형층 커널은 K 타일당 원소 수 32, 64, 128을 지원한다. 128은 독립 선형층 API에서 선택할 수 있다. 사전 준비형 경로, tail-wave 경로, Stream-K 경로에는 기존 제약이 적용된다. 행 타일은 65행 사례에서 32, 나머지에서 64로 고정했다. 출력 열 타일은 64, 행 그룹은 4, 워프 수는 4이며 소프트웨어 파이프라인은 기본값을 사용했다. Split-K 부분 결과의 저장 공간은 논리적 출력 크기와 분할 수에 비례한다. 차원이 타일 크기의 배수가 아니면 K 타일 크기에 따라 분할 경계가 달라질 수 있다.

독립 시드를 쓴 프로세스 3개에서 각 설정에 같은 FP16 입력 텐서와 재사용 출력 버퍼를 사용하고, CUDA Graph를 50회 실행하는 배치를 설정별로 번갈아 7번 측정했다. 각 결과를 FP64에서 FP16으로 반올림한 기준값과 비교하고 입력 변경 후 재실행도 검사했다. PyTorch는 자체적으로 커널을 선택했다. 별도 테스트에는 BF16, 홀수 차원 끝부분, 비어 있는 분할 구간을 포함했다.

Nsight Systems로 설정마다 분할 수 1에서 32회 호출을 기록했다. 타일 경계에 맞는 512×4096×4096 행렬과 홀수 차원의 65×2049×1025 행렬을 비교했고, 두 캡처 모두에서 CUDA 커널 실행 자원 정보를 추출했다. RTX 3080, 드라이버 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2를 사용했다. 소스 커밋은 `9d9afbe`이다.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --k-sweep --seed "$seed" --out "seed-$seed.csv"
done
for k in 32 64 128; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "aligned-k$k" python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --profile 4 --profile-tile-m 64 --profile-tile-k "$k"
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "odd-k$k" python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --profile 4 --profile-tile-m 32 --profile-tile-k "$k" --profile-odd
done
```

## 결과

프로세스 간 CUDA Graph 지연 시간 중앙값(µs).

| M × N × K | 분할 수 | K 타일 32 | K 타일 64 | K 타일 128 | PyTorch |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 1 | 29.74 | 28.96 | 247.91 | 39.51 |
| 65 × 2049 × 1025 | 4 | 24.66 | 27.28 | 282.75 | 35.72 |
| 129 × 4096 × 2048 | 1 | 60.74 | 61.44 | 73.42 | 77.43 |
| 129 × 4096 × 2048 | 4 | 75.39 | 75.88 | 105.66 | 77.50 |
| 512 × 4096 × 4096 | 1 | 316.95 | 312.75 | 372.06 | 314.27 |
| 512 × 4096 × 4096 | 4 | 362.41 | 367.00 | 469.65 | 310.60 |
| 1024 × 2048 × 1024 | 1 | 80.09 | 81.80 | 106.49 | 79.46 |
| 1024 × 2048 × 1024 | 4 | 142.81 | 141.45 | 212.89 | 80.08 |

모든 측정 조건의 중앙값에서 K 타일 128이 32와 64보다 느렸다. 타일 경계에 맞는 행렬에서 타일 32, 64, 128의 커널 실행 시간은 각각 322.04, 321.89, 384.50 µs였고 프로그램당 동적 공유 메모리는 16, 32, 64 KiB였다. 홀수 차원 행렬의 커널 실행 시간 중앙값은 같은 순서로 28.35, 27.73, 239.74 µs였다. 자원 사용량과 실행 시간만으로는 홀수 차원에서 느려진 원인을 특정할 수 없다. 기본 K 타일 크기는 32이다.

[홀수 K를 고정한 물리적 행 스트라이드 비교](pitched-operands/README.ko.md)
