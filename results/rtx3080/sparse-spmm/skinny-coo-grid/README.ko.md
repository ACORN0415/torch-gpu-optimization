# 출력 폭이 작은 SpMM의 COO 간선 분할

[English](README.md)

[압축 행 인덱스와 결정적 CSR SpMM 후속 실험](compact-ordered/README.ko.md)

SNACK-COO의 출력 열별 간선 분할 방식을 참고해 Triton 후보를 비교했다. 고정 CSR 마스크에서 COO 행 ID를 한 번 준비하고, 각 CTA가 한 출력 열과 연속된 128개 또는 256개 간선을 처리한다. 직접 방식은 곱마다 원자적 덧셈을 한다. 구간 스캔 방식은 CTA 내 같은 행의 곱을 먼저 합산한다. 두 방식 모두 호출마다 출력을 0으로 초기화한다. [SNACK-COO 원 논문 3.2절](https://arxiv.org/html/2610.04093v1#S3.SS2)

RTX 3080에서 출력 폭 1, 2, 4와 동일한 BF16 또는 FP16 입력, 호출자 제공 FP32 출력을 사용했다. Natural CSR과 cuSPARSE 두 알고리즘을 기준으로 비교했다. 조건마다 시드 3개와 순서를 섞은 9회 측정을 사용했다. COO 준비 시간은 별도로 기록했고 출력 초기화는 측정에 포함했다.

| 입력 | 확인한 가장 빠른 CSR·cuSPARSE 기준 대비 Graph 시간 감소율 범위 |
| --- | ---: |
| Wiki-Vote | 40.4~60.2% |
| ca-AstroPh | 7.1~37.7% |
| ca-GrQc | 21.3~49.1% |
| email-Eu-core | 39.1~44.5% |
| p2p-Gnutella08 | −8.7~10.2% |
| bcsstk17 | −181.9~−39.6% |
| 균일한 95% 희소 합성 입력 | −331.4~−91.3% |

표는 각 폭과 dtype에서 계열별 최저 지연 후보를 골라 시드별 시간 감소율 중앙값을 비교한 것이다. Wiki-Vote 폭 1에서 스캔은 Graph 재실행 4.19 µs로 가장 빠른 기준의 7.06 µs보다 빨랐다. Nsight Systems로 방식당 32회 추적했을 때 직접 COO 커널은 8.19 µs, 스캔 커널은 3.78 µs였고 초기화 커널이 각각 1.15 µs였다.

입력·dtype·폭·시드 99개 조합이 FP64 참조와 입력 변경 후 Graph 재실행 검사를 통과했다. 전체 최대 절대 오차는 `2.16e-6`이었다. COO 행 ID에는 비제로당 4바이트가 추가되고 CTA 간 원자적 덧셈 순서는 달라질 수 있어, 이번 커널은 실험 경로에 두었다. RTX 3080 공유 잠금과 CUDA 계산 프로세스 확인을 사용했다. WSL의 측정 시작 사용률은 두 실행에서 각각 29%, 19%였다.

[재현 명령](README.md#reproduce) · [요약](summary.csv) · [Nsight 커널](nsys-kernels.csv) · [GPU 상태](telemetry.csv)
