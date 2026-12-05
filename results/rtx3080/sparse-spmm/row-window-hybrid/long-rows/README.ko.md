# RTX 3080에서 긴 CSR 행의 작업 분배

[English](README.md)

기존 하이브리드 SpMM에서 긴 CSR 잔여 행을 처리하는 두 가지 경로를 추가했습니다. **넓은 K 타일**은 설정한 길이 이상인 행에 K=16·32·64 타일을 써서 한 번의 커널 실행으로 처리합니다. 별도 GPU 작업 버퍼를 쓰지 않습니다. **다중 CTA 분할**은 긴 행을 일정 길이로 나눠 FP32 부분합을 계산한 뒤 다른 커널에서 합칩니다. bias와 ReLU, 출력 형변환은 마지막에 한 번씩 적용합니다. Tensor Core와 짧은 행 패킹을 유지하고 분할할 행이 없거나 버퍼 한도를 넘으면 기존 경로를 사용합니다.

RoDe 공개 CUDA 소스에는 FP32·FP64 경로가 있으며, 필요한 부분합은 원자적 덧셈으로 모읍니다. 이번 측정은 FP16·BF16 입력과 FP32 부분합 버퍼 및 최종 합산을 사용합니다. 행의 규칙성에 따라 처리 방법을 나누는 설계에는 RoDe, RSH-SpMM, Swift를 참고했습니다. [RoDe 논문](https://craft.cs.tsinghua.edu.cn/publication/a-row-decomposition-based-approach-for-sparse-matrix-multiplication-on-gpus/) · [RoDe 소스](https://github.com/CRAFT-THU/RoDe/blob/f446e29802015df3d2fd9cc904f4cbe0cce97f3a/RoDe_SpMM/RoDeSpmm.cu) · [RSH-SpMM](https://arxiv.org/html/2603.08734v1#S3.SS3.SSS3) · [Swift](https://2026.hpca-conf.org/details/hpca-2026-main-conference/42/Swift-High-Performance-Sparse-Dense-Matrix-Multiplication-on-GPUs)

## 반복 측정

합성 크기 513×1024, 2048×8192, 8192×16384와 실데이터 3종, 출력 폭 32·64·67·128, FP16·BF16, 시드 3개를 사용해 114건을 실행했습니다. 같은 FP32 출력 버퍼에서 방식별 9회 CUDA Graph 타이밍을 수집했습니다. 총 1,206개 방식별 설정이 FP64 비교와 입력 변경 후 재생 검증을 통과했습니다. 별도 정밀 검증에서 표현이 정확한 입력을 사용한 26개 설정이 FP64와 일치했고, 패딩 출력과 입력 변경 그래프 재생 78회를 확인했습니다. [GPU 검증 로그](correctness.txt)

| FP16 행렬과 출력 폭 | 기본 통합 (µs) | 넓은 K 타일 (µs) | 다중 CTA 분할 (µs) | cuSPARSE (µs) |
| --- | ---: | ---: | ---: | ---: |
| 편향 합성 513×1024, 64 | 13.50 | 10.34 | 6.18 | 10.85 |
| 편향 합성 2048×8192, 32 | 38.98 | 22.94 | 6.59 | 14.24 |
| 편향 합성 8192×16384, 128 | 123.42 | 72.93 | 20.77 | 48.86 |
| wiki-Vote, 32 | 14.66 | 11.04 | 13.44 | 20.86 |
| wiki-Vote, 67 | 59.30 | 45.47 | 46.02 | 23.81 |
| email-Eu-core, 32 | 6.05 | 4.74 | 8.48 | 10.75 |

각 열은 해당 방식의 최속 고정 설정에 대한 시드별 중앙값 3개의 중앙값입니다. CSV에는 무거운 블록 우선도 포함했습니다. wiki-Vote 폭 32에서는 이 대조군이 12.13 µs였습니다. 길이 편향이 큰 합성 입력에서는 다중 CTA 분할이 가장 빨랐습니다. 일부 실제 입력의 폭 32에서는 넓은 K 타일이 가장 빨랐고, wiki-Vote 폭 67과 128에서는 cuSPARSE가 가장 빨랐습니다. 균일 입력은 기본 경로를 유지합니다. 편향 2048×8192, 폭 32에서 다중 CTA는 8개 행을 244개 조각으로 나누며 FP32 작업 버퍼 31,232바이트와 메타데이터 2,024바이트를 사용합니다.

Nsight에서 편향 합성 행렬 폭 32는 기본 커널 40.29 µs, 넓은 K 24.00 µs였습니다. 다중 CTA는 일반 행 계산 1.98 µs, 부분합 2.56 µs, 최종 합산 1.82 µs인 커널 세 개를 실행했습니다. wiki-Vote 폭 32에서는 단일 커널의 중앙값이 15.18 → 11.36 µs였습니다. [Nsight Systems CSV](profile/)

측정 당시 작업공간의 원래 소스 경로와 해시는 결과 JSON에 기록했습니다. 실험 중 패키지의 폴더 구조를 정리했고, 현재 실행 명령은 [영어 README](README.md#reproduce)에 있습니다. [FP16 원본](threshold128-fp16.csv) · [BF16 원본](threshold128-bf16.csv) · [513×1024 원본](threshold256-fp16-513x1024.csv) · [8192×16384 원본](threshold256-fp16-8192x16384.csv)
