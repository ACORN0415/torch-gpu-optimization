# RTX 3080에서 작은 M과 긴 K의 FP16 GEMM 비교

[English](README.md)

정렬 조건을 만족하는 다섯 입력에서 Triton의 가장 빠른 고정 Split-K가 테스트한 CUTLASS의 최속 구성보다 1.8~15.2% 빨랐습니다. 1 × 64 × 131,072에서는 PyTorch가 전체에서 가장 빨랐고, Stream-K끼리 비교하면 CUTLASS가 빨랐습니다.

단위는 µs입니다. 시드 3개에서 시드당 50회 재생을 7묶음씩 측정하고, 전체 CUDA Graph 묶음의 중앙값을 구했습니다. 표는 각 구현과 스케줄에서 가장 낮은 중앙값입니다.

| M × N × K | PyTorch | Triton Split-K | CUTLASS Split-K | Triton Stream-K | CUTLASS Stream-K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 64 × 131,072 | 29.57 | 31.01 (128) | 36.57 (64) | 48.70 | 42.41 |
| 1 × 192 × 65,536 | 43.54 | 42.00 (128) | 46.33 (32) | 43.68 | 51.38 |
| 4 × 384 × 32,768 | 42.58 | 41.76 (64) | 46.18 (16) | 44.28 | 50.22 |
| 16 × 1,536 × 16,384 | 87.43 | 78.89 (8) | 80.30 (8) | 81.20 | 94.00 |
| 16 × 2,048 × 4,096 | 39.53 | 30.76 (8) | 32.01 (4) | 30.82 | 34.39 |

괄호는 분할 수입니다. 양쪽 모두 4·8·16·32·64·128분할을 비교했습니다. CUTLASS는 64×64×32와 128×128×32 타일의 일반 GEMM, 병렬 Split-K, 자동 Stream-K를 사용했습니다. Triton은 일반 GEMM과 워커 68개·136개의 Stream-K를 측정하고, Stream-K 작업공간은 압축과 패딩 형식을 모두 실행했습니다. CUTLASS에서는 다섯 입력 모두 64×64 타일의 Split-K가 가장 빨랐습니다. 일반 GEMM 결과는 CSV에 있습니다.

가장 빠른 Triton Split-K는 가장 빠른 CUTLASS Split-K와 같거나 더 큰 작업공간을 사용했습니다. 1 × 64 × 131,072에서는 각각 32 KiB와 16 KiB였고, 16 × 1,536 × 16,384에서는 둘 다 768 KiB였습니다. 1 × 192 × 65,536에서는 136워커 Triton Stream-K의 작업공간이 패딩 1,088 KiB에서 압축 68 KiB로 줄었습니다. CUTLASS Stream-K는 약 2,112 KiB를 사용했고, 두 Triton 배치의 재생 시간은 압축 43.84 µs, 패딩 43.68 µs였습니다.

모든 경로에서 같은 FP16 입력, FP32 누산, 재사용 FP16 출력 버퍼를 사용했습니다. 435개 조합에서 FP16으로 반올림한 FP64 기준값과 모든 원소를 비교했고, 입력 부호를 바꿔 CUDA Graph를 재생한 뒤에도 같은 검사를 통과했습니다. 허용 오차는 `atol=0.125, rtol=0.002`이며 초기 비교의 최대 절대 오차는 0.5였습니다. 컴파일, CUTLASS 계획 생성, 그래프 캡처 때의 메모리 할당은 재생 시간에서 제외했습니다.

기존 실험에서는 M이 더 큰 형상에서 CUTLASS가 빨랐던 사례도 있습니다. 이 실험은 RTX 3080 한 장, FP16 정렬 입력과 CUTLASS 타일 두 종류를 대상으로 했습니다. [기존 비교](../README.ko.md) · [기존 홀수 간격 긴 K 실험](../../balanced-stream-work/deep-k/)

## Nsight Systems

1 × 64 × 131,072의 부분합 생성·합산 커널 중앙값은 Triton Split-K에서 27.41·2.85 µs, CUTLASS Split-K에서 31.57·5.47 µs였습니다. Triton Stream-K의 두 커널은 각각 29.39·21.11 µs였고, CUTLASS Stream-K는 단일 커널에서 44.26 µs였습니다. 16 × 1,536 × 16,384에서는 Triton Split-K의 두 커널이 76.31·2.30 µs, CUTLASS가 77.35·2.72 µs였습니다. 각 프로파일은 그래프 벤치마크와 별도로 Eager 호출 32회를 측정했습니다. [프로파일](profile/)

[환경과 재현 명령](README.md#reproduce) · [시드 1](seed-1.csv) · [시드 2](seed-2.csv) · [시드 3](seed-3.csv)

[좁은 출력 열 타일과 동일 K 타일 대조군](narrow-tiles/README.ko.md)

[새 입력에서 검증한 Split-K 크기 기반 선택 규칙](shape-policy/README.ko.md)

[홀수 행 간격에서 가중치 준비형 Split-K](odd-packed/README.ko.md)

[FP16·BF16 부분합 생성 워프 수 비교](producer-warps/README.ko.md)

[부분합 파이프라인 깊이와 K 정렬 비교](pipeline-depth/README.ko.md)

[작은 출력에서 Split-K 합산 블록 크기 비교](reduction-block/README.ko.md)
