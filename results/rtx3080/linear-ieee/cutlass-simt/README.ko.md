# RTX 3080 CUTLASS SIMT와 Triton 고정 순서 Linear 비교

[English](README.md)

두 방식에 같은 FP32 활성값과 K×N으로 패킹한 FP16·BF16 가중치를 사용했습니다. 가중치는 커널 안에서 FP32로 변환하고 FP32 FMA로 누산합니다. CUTLASS v3.8.0의 SM80 SIMT 16×64×8 커널을 SM86으로 컴파일했습니다. Triton과 같은 K 구간에 FP32 부분합을 기록한 뒤, 양쪽 모두 같은 Triton 커널로 구간 순서대로 더합니다. [CUTLASS Split-K 커널](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/kernel/gemm_splitk_parallel.h) · [디바이스 래퍼](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/device/gemm_splitk_parallel.h)

표본 출력 열은 독립 FP64 기준과 검증했고, 비트 차이는 전체 출력과 기록 가능한 모든 부분합에서 집계했습니다. 입력을 바꾼 CUDA Graph 재실행도 확인했습니다. 독립 기계어 검사에서 네이티브 가중치 유형 세 가지 모두 FP32 FFMA를 확인했습니다. 측정 전에 가중치를 패킹했고, 각 경로의 부분합 버퍼를 기록했습니다.

SM86의 패킹 저정밀 경로는 출력 폭이 큰 경우 더 넓은 타일을 사용하고, 작은 폭에는 두 워프를 씁니다. 큰 K와 배치 16 초과 조건에서는 K 타일 폭을 16으로 사용합니다. 마지막 유효 K가 기존 16개 타일에서 정확히 끝날 때도 같은 폭을 유지합니다. K를 512개씩 나누고 구간 순서대로 더하는 방식은 두 구현에서 같습니다.

## RTX 3080 결과

기본 48개, 타일 선정에 쓰지 않은 42개, 별도 반복 12개와 K=1·16개 단위로 정확히 끝나는 경계 2개를 측정했습니다. 104개 조건에서 출력, 입력 변경 후 CUDA Graph 재실행, 기록된 부분합의 비트 차이가 모두 0이었습니다. 같은 조건의 두 커널이 쓰는 명시적 부분합 버퍼 크기는 같습니다.

| 세션 | CUTLASS보다 빠른 Graph 조건 | Graph 시간 중앙 감소율 |
| --- | ---: | ---: |
| 기본 | 48/48 | 19.68% |
| 별도 검증 | 36/42 | 4.53% |
| 반복 | 12/12 | 9.37% |

기존의 고정 타일인 출력 열 32개·K 폭 16·4워프와 비교하면 새 선택 규칙의 Graph 시간이 세 세션에서 각각 **35.73%·37.01%·42.46%** 줄었습니다. N=K=4,096의 기본 실험에서 배치 8은 Triton이 **90.22→56.50µs**, CUTLASS가 **58.54µs**였습니다. 배치 32는 각각 **179.31→95.95µs**, **113.95µs**였습니다. 별도 검증의 12×6,145×3,073 조건에서는 CUTLASS가 6건 모두 앞섰고, 중앙값은 CUTLASS **73.25µs**, Triton **87.71µs**였습니다.

BF16 배치 32, N=K=4,096의 Nsight Systems 캡처에서 부분합 생성 시간 중앙값은 Triton 고정 타일 **170.924µs**, 새 선택 규칙 **90.760µs**, CUTLASS **108.459µs**였습니다. 각 경로의 Graph 호출 32개를 캡처했고, 모두 같은 합산 커널을 사용했습니다. [쌍별 결과](summary.csv) · [별도 검증 원본](heldout.csv) · [Nsight 커널 요약](profile/) · [GPU 정확도](correctness.txt)

[경계 크기 비교와 프로파일](edge-geometry/README.ko.md)

## 재현

[영문 재현 명령](README.md#reproduce)에 CUTLASS 버전, GPU 빌드, 기본·미사용 형상·반복 측정과 Nsight 인수가 있습니다.
