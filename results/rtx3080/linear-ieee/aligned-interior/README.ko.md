# SM86 고정 순서 IEEE Linear의 가중치 정렬과 내부 타일 최적화

[English](README.md)

`pack_linear_ieee_weight(weight, align_columns=True)`로 저정밀 가중치를 한 번 패킹하면 물리적 행 간격이 128개 원소 단위로 정렬됩니다. 논리적인 `(N, K)` 크기는 그대로입니다. SM86의 FP16·BF16 패킹 경로에서 출력 열과 K 구간이 모두 유효한 타일은 해당 입력의 경계 검사를 생략합니다. 적용 조건은 배치 9~16, 128열 미만의 마지막 타일이 있는 N 4,096 이상, K 2,048 이상, 512개 단위의 K 분할, 그리고 가중치 주소와 행 간격 정렬입니다. 마지막 출력과 K 타일, 활성화 행에는 여전히 경계 검사를 적용합니다. FP32 FMA와 분할된 부분합을 더하는 순서는 같습니다.

```python
from torch_gpu_optimization.linear.linear_ieee import pack_linear_ieee_weight, prepare_linear_ieee

packed = pack_linear_ieee_weight(weight, align_columns=True)
run = prepare_linear_ieee(activation, packed)
output = run()
```

성능 측정은 패킹을 마친 뒤 진행합니다. 기존 패킹을 정렬된 가중치로 교체하면 상주 메모리가 `K * (ceil(N/128)*128 - N) * 원소당 바이트`만큼 늘어나며, 분할 부분합 작업 공간은 같습니다. 두 버퍼를 함께 보관하면 정렬된 버퍼 전체 크기가 추가됩니다.

## RTX 3080 결과

행렬 크기 9개에 정규분포와 균등분포의 시드를 각각 두 개씩 사용했습니다. 두 자료형을 포함해 총 72개 조건을 비교했습니다. 전체 출력은 고정 타일 Triton과 비트 단위로 일치했고, 입력을 바꾼 CUDA Graph 재생도 통과했습니다. 표본 출력은 FP64와 비교했고, 노출된 모든 부분합의 비트도 비교했습니다. 두 준비형 Triton 정책은 최종 출력만 노출합니다.

새 경로를 실제 사용하는 5개 크기의 40개 조건을 아래에 집계했습니다. 표의 감소율은 각 조건의 Graph 시간을 쌍으로 비교해 구한 중앙값입니다. 정렬 후 경계 검사를 유지한 대조군은 새 경로와 가중치 배치, 타일 크기 및 워프 수가 같습니다.

| 비교 대상 | 새 Triton 경로 우세 | Graph 시간 중앙 감소율 |
|---|---:|---:|
| 기존 패킹 Triton | 36/40 | 17.51% |
| 정렬 후 경계 검사를 유지한 Triton | 39/40 | 10.18% |
| 기존 패킹 CUTLASS SIMT | 20/40 | 0.07% |
| 같은 정렬을 쓴 CUTLASS SIMT | 19/40 | −0.46% |

`12×6145×3073`의 Graph 중앙값은 기존 Triton **88.28µs**, 정렬만 적용한 Triton **82.92µs**, 내부 타일까지 최적화한 Triton **73.55µs**, 같은 정렬을 쓴 CUTLASS **72.98µs**였습니다. 이 크기에서 정렬된 가중치 한 벌은 기존 패킹보다 780,542바이트(2.07%)를 더 사용합니다. `15×7425×3089`에서는 새 Triton이 **82.33µs**, 정렬 CUTLASS가 **90.90µs**였고, `9×4097×3073`에서는 각각 **54.55µs**, **49.21µs**였습니다. Eager 실행 시간은 시드별 변동이 컸습니다. Graph 비교를 근거로 정렬 패킹을 선택 옵션으로 제공합니다.

Nsight Systems에서 BF16 `12×6145×3073`의 행렬곱 커널 시간 중앙값은 기존 Triton **85.530µs**, 정렬만 적용한 Triton **81.994µs**, 내부 타일까지 최적화한 Triton **70.916µs**, 같은 정렬을 쓴 CUTLASS **71.530µs**였습니다. 각 경로의 Graph 호출 32개를 측정했습니다. 정렬된 세 경로의 공통 합산 커널은 각각 약 2.75~2.77µs였습니다.

[정규분포 입력 CSV](production-interior-normal.csv) · [균등분포 입력 CSV](production-interior-uniform.csv) · [GPU 정확도](correctness.txt) · [Nsight 커널 요약](profile/)

[빌드 및 재현 명령](README.md#reproduce)
