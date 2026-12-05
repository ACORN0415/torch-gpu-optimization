# RTX 3080에서 FP16 잔차 SpMM 융합

[English](README.md)

Triton 잔차 커널은 행 하나와 최대 32개의 RHS 열에 대해 FP32로 곱하고 합산합니다. 기존 FP16 cuSPARSELt 출력을 읽어 제자리에서 갱신하므로 별도 잔차 출력과 텐서 합산이 사라집니다. 각 원소의 주소가 고유하고 입력과 저장공간이 겹치지 않는 새 출력이 필요합니다. 16비트 구현은 입력 열을 최대 65,536개까지 지원합니다. 두 구현 모두 32비트 행 포인터를 유지하고 주소는 64비트로 계산합니다.

같은 행렬, 구조화 패킹, 잔차의 비영 위치를 사용해 PyTorch 분할, int32 융합, uint16 융합을 비교합니다. int32와 uint16 융합은 열 표현만 다릅니다. PyTorch 분할과 융합은 잔차 행렬곱의 구현과 반올림 순서가 모두 다릅니다. 융합 경로는 이미 FP16으로 반올림된 구조화 결과에 잔차를 FP32로 누산해 더한 뒤 FP16으로 저장합니다.

세 시드, 작업 부하, CUDA Graph 측정 방법, 가중치 및 할당자 메모리 정의는 [상위 실험](../README.ko.md)과 같습니다. 두 융합 열 표현의 결과가 정확히 일치하는지 확인하고, 각 결과를 FP64에서 FP16으로 반올림한 같은 기준값과 비교합니다. 별도 테스트는 부호 없는 16비트 인덱스의 최댓값, 빈 타일과 꼬리 타일, stride가 있는 피연산자, 입력 갱신 후 Graph 재생을 검사합니다. 소스 커밋은 `2130395`입니다.

```sh
python -m torch_gpu_optimization.sparse.weights.checks.sparse_weight_residual_test
for size in 1024 4096; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for method in split split-i32 split-u16; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda --sample=none -o "$method" \
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench --size 4096 --profile "$method"
  nsys stats --report cuda_gpu_kern_sum --format csv "$method.nsys-rep"
done
```

## 결과

세 시드의 CUDA Graph 지연시간 중앙값입니다. 단위는 µs입니다.

| 가중치 | RHS | 밀집 | PyTorch 분할 | int32 융합 | uint16 융합 |
|---|---:|---:|---:|---:|---:|
| 1024² | 8 | 9.55 | 36.63 | 21.24 | 21.39 |
| 1024² | 32 | 9.49 | 32.69 | 20.22 | 19.96 |
| 1024² | 128 | 13.46 | 38.71 | 27.83 | 27.75 |
| 4096² | 8 | 58.58 | 217.94 | 74.59 | 74.26 |
| 4096² | 32 | 57.02 | 231.10 | 92.62 | 91.18 |
| 4096² | 128 | 144.27 | 316.34 | 255.73 | 254.01 |

4096²에서 시드 1의 가중치 저장량은 밀집 32 MiB, PyTorch 분할과 int32 융합 27.02 MiB, uint16 융합 24.02 MiB입니다. RHS 너비 128에서 Eager 추가 할당량은 3.50 MiB에서 3.00 MiB로 줄었으며, 밀집 대조군은 1.00 MiB를 사용합니다. RHS 너비 8과 32에서는 잔차가 실행되기 전에 구조화 호출이 피크에 도달하므로 측정된 추가 피크가 동일합니다.

4096², RHS 너비 32에서 Nsight Systems가 기록한 호출당 커널 수는 PyTorch 분할 6개, 두 융합 경로 각각 2개입니다. cuSPARSE 잔차 계산만의 중앙값은 191.06 µs입니다. 출력 갱신까지 포함한 융합 잔차는 int32에서 50.56 µs, uint16에서 48.90 µs였습니다. 두 융합 표현은 전체 실험에서 결과가 정확히 일치했습니다. 반올림된 FP64 기준에 대한 최대 상대 L2 오차는 융합 경로 약 0.00035, PyTorch 분할 약 0.00038이었습니다. 무작위 행렬 비교 6개에서 밀집 경로가 모두 가장 빨랐습니다.

[잔차의 K 및 RHS 타일 튜닝](tiles/README.ko.md)

[패킹된 잔차 원소 로드](packed/README.ko.md)

[범위 검사를 적용한 밀집 피연산자의 32비트 오프셋](offsets/README.ko.md)
