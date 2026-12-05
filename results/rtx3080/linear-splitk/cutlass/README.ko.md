# RTX 3080에서 CUTLASS와 Triton FP16 행렬곱 비교

[English](README.md)

M=1과 M=16에서는 Triton이 테스트한 CUTLASS 구성보다 빨랐고, M=65에서는 사실상 동률이었습니다. M=129와 M=512에서는 CUTLASS가 앞섰습니다. 두 형상에서 가장 빠른 Triton 경로는 K를 분할하지 않는 일반 GEMM이었습니다. M=1에서는 PyTorch가 전체에서 가장 빨랐습니다.

| M × N × K | PyTorch | 가장 빠른 Triton | 가장 빠른 CUTLASS |
| --- | ---: | ---: | ---: |
| 1 × 512 × 4096 | 11.18 | 12.74 Stream-K | 13.60 Stream-K |
| 16 × 2048 × 4096 | 39.55 | 31.54 Split-K | 32.62 Split-K |
| 65 × 2048 × 1024 | 22.94 | 13.70 일반 | 13.82 일반 |
| 129 × 4096 × 2048 | 79.50 | 61.17 일반 | 59.45 일반 |
| 512 × 4096 × 4096 | 325.28 | 331.65 일반 | 316.27 Stream-K |
| 65 × 2049 × 1025 | 35.90 | 24.78 일반 | 정렬 조건 미충족 |

| M × N × K | Triton Split-K | CUTLASS Split-K | Triton Stream-K | CUTLASS Stream-K |
| --- | ---: | ---: | ---: | ---: |
| 1 × 512 × 4096 | 13.15 | 16.24 | 12.74 | 13.60 |
| 16 × 2048 × 4096 | 31.54 | 32.62 | 32.50 | 35.35 |
| 65 × 2048 × 1024 | 18.53 | 16.71 | 22.18 | 14.21 |
| 129 × 4096 × 2048 | 106.21 | 80.61 | 269.86 | 59.78 |
| 512 × 4096 × 4096 | 1032.91 | 405.07 | 1250.94 | 316.27 |

단위는 µs입니다. 시드가 다른 프로세스 3개에서 각 방법의 CUDA Graph를 50회 재생하는 묶음을 7번씩 교차 측정하고 중앙값을 구했습니다. 모든 경로는 동일한 FP16 입력과 출력 버퍼를 사용하고 FP32로 누산했습니다. 컴파일, 계획 초기화, 메모리 할당은 재생 시간에서 제외했습니다. 검증할 때마다 출력을 NaN으로 덮어쓴 뒤 FP16으로 반올림한 FP64 기준값과 모든 원소를 비교했습니다. 입력 부호를 반대로 바꾼 뒤 그래프 재생 결과도 확인했습니다. 지원되는 162개 조합이 모두 `atol=0.125, rtol=0.002` 기준을 통과했고, 처음 실행의 최대 절대 오차는 0.25였습니다.

CUTLASS v3.8.0의 FP16 텐서 코어 커널을 SM86용으로 컴파일했습니다. 64×64×32와 128×128×32 타일에서 일반 GEMM, 4분할 병렬 Split-K, 자동 Stream-K를 실행했습니다. Triton은 Split-K에 분할 4개, Stream-K에 SM당 워커 하나를 사용했습니다. CUTLASS의 Stream-K 스케줄러는 형상에 따라 일반 데이터 병렬 방식도 선택할 수 있습니다. 홀수 간격의 입력은 이번 CUTLASS 커널의 8원소 벡터 정렬을 만족하지 않았습니다. 이번 비교 범위는 위 타일 두 가지이며 패딩 비용은 측정하지 않았습니다. [CUTLASS Ampere Stream-K 예제](https://github.com/NVIDIA/cutlass/blob/v3.8.0/examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk.cu)

M=16의 Split-K 작업공간은 두 구현 모두 512 KiB였습니다. M=1에서 가장 빠른 Stream-K의 작업공간은 Triton 34 KiB, CUTLASS 약 2 MiB였습니다. M=65에서는 가장 빠른 CUTLASS Stream-K가 약 32 KiB를 사용했고 Triton은 544 KiB를 사용했습니다. CSV의 작업공간 수치는 입출력 텐서와 런타임 관리 비용을 제외한 값입니다. PyTorch 내부 작업공간은 별도로 집계하지 않았습니다.

## 소스에서 확인한 성능 차이

CUTLASS v3.8.0은 출력 타일 수, 타일당 K 반복 수, 사용 가능한 SM 수, SM당 동시에 실행할 수 있는 블록 수로 Stream-K 적용 여부를 판단합니다. 대부분의 타일을 일반 GEMM 방식으로 처리하고 남은 구간에만 K 분할을 적용할 수 있습니다. 비용 대비 이득이 낮으면 전체에 일반 방식을 씁니다. 분할된 타일의 부분합은 마지막 계산 블록이나 같은 커널 실행에 포함된 전용 리덕션 블록이 합칩니다. Nsight에서 커널이 한 번 보이는 것은 두 방식 모두와 일치합니다. [스케줄 선택](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/threadblock/threadblock_swizzle_streamk.h#L243-L395) · [부분합 처리](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/kernel/gemm_universal_streamk.h#L960-L1074)

기존 Triton Stream-K는 전체 출력 타일의 K 반복을 고정된 실행 블록에 나눕니다. 한 블록이 타일을 끝까지 계산하면 출력에 직접 쓰고, 여러 블록에 걸친 타일은 FP32 부분합을 저장한 뒤 별도 커널로 합칩니다. 129 × 4096 × 2048에서는 기존 16 × 64 × 32 설정이 출력 타일 576개를 실행 블록 68개에 나눴고, CUTLASS의 64 × 64 × 32 설정은 출력 타일 192개에서 시작했습니다. Triton의 타일 높이, 실행 블록 수, 파이프라인을 함께 조정하자 Nsight에서 계산 커널 중앙값이 245.58에서 63.97 µs로 줄었습니다. 기존 합산은 2.27 µs였습니다. 원래 격차의 대부분은 계산 커널에서 발생했습니다. 세 설정을 함께 바꿨으므로 각 설정의 효과와 메모리 트래픽의 기여도는 이 실험에서 따로 측정되지 않았습니다. [Triton 구현](../../../../src/torch_gpu_optimization/linear/linear_splitk.py#L552) · [타일·파이프라인 실험](stream-tiles/README.ko.md)

병렬 Split-K는 양쪽 모두 합산 커널을 별도로 실행합니다. 홀수 크기와 긴 K를 사용한 후속 실험에서 Triton의 분할 경계만 바꾸자 3 × 255 × 32,771의 중앙값은 30.37에서 30.66 µs로 바뀌었습니다. 같은 형상에서 패딩된 CUTLASS 출력 뷰의 입력 복사와 합산은 각각 2.75, 4.58 µs였고, 부분합 계산은 CUTLASS 27.36 µs, Triton 26.99 µs였습니다. 이 형상과 래퍼에서 관찰한 차이를 실행 단계별로 확인할 수 있습니다. [Split-K 소스와 동일 조건 실험](deep-k/odd-packed/padded-cutlass/source-comparison/README.ko.md)

## Nsight Systems 프로파일링

M=16에서 Eager 호출 32회를 프로파일링했습니다. Triton Split-K의 부분합 생성과 최종 합산 커널 중앙값은 각각 27.92µs, 2.18µs였고, CUTLASS는 29.57µs, 2.27µs였습니다. M=129에서 Triton Stream-K는 부분합 생성 247.55µs, 최종 합산 2.35µs였습니다. CUTLASS 64×64 타일의 Stream-K와 일반 GEMM은 각각 커널 하나를 실행했고 중앙값은 64.81µs, 63.46µs였습니다. 프로파일링은 CUDA Graph 측정과 별도로 진행했습니다.

[Triton Split-K](case-1-triton-splitk.csv) · [CUTLASS Split-K](case-1-cutlass-splitk-64.csv) · [Triton Stream-K](case-3-triton-streamk.csv) · [CUTLASS Stream-K](case-3-cutlass-streamk-64.csv) · [CUTLASS GEMM](case-3-cutlass-basic-64.csv)

[재현 명령](README.md#reproduce) · [시드 1](seed-1.csv) · [시드 2](seed-2.csv) · [시드 3](seed-3.csv)

[Stream-K 타일 높이와 부분합 생성 파이프라인 후속 실험](stream-tiles/README.ko.md)

[넓은 출력 타일과 앞쪽 타일 그룹화를 적용한 마지막 구간 Split-K](tail-tiles/README.ko.md)

[작은 M과 긴 K에서의 CUTLASS 비교](deep-k/README.ko.md)
