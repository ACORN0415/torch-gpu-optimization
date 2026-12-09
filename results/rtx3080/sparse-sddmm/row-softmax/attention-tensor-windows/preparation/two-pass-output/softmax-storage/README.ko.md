# 2단계 CSR Attention에서 QK 점수 버퍼 재사용

[English 및 재현 방법](README.md)

샘플 QK 곱과 softmax가 별도 커널을 쓰는 경우, softmax가 내부 FP32 점수 배열에 확률을 덮어쓴다. 각 CTA는 서로 다른 CSR 행 전체를 읽고 합산한 뒤 같은 위치에 쓴다. 독립 `csr_row_softmax` API는 호출자가 제공한 점수 배열을 그대로 보존한다. 최종 SpMM은 이전과 같이 FP32 확률 배열을 읽는다.

RTX 3080에서 QK 폭 79, 값 폭 67, BF16 입력을 사용했다. 호출자 출력은 두 비교군에서 모두 미리 할당했고, 점수와 확률을 분리하는 경로와 점수 버퍼를 덮어쓰는 경로를 비교했다.

| 행렬 | 출력 | 최대 추가 할당량 | Graph 지연 감소율 중앙값 |
|---|---|---:|---:|
| wiki-Vote | FP32 | 830,464 → 415,232B | 0.44% |
| wiki-Vote | BF16 | 830,464 → 415,232B | 0.07% |
| ca-AstroPh | FP32 | 4,020,224 → 2,010,112B | 0.70% |
| ca-AstroPh | BF16 | 4,020,224 → 2,010,112B | 0.63% |

최대 추가 할당량은 절반으로 줄었지만, Graph 예약량은 wiki-Vote 2MiB, ca-AstroPh 20MiB로 각각 같았다. wiki-Vote의 Nsight에서 커널 수는 같았으며 softmax 커널 중앙값은 22.305→22.306µs였다. 측정된 주된 효과는 간선 수만큼의 FP32 버퍼 하나를 없앤 것이다.

확률과 최종 출력은 기존 경로와 비트 단위로 일치했고, Q를 바꾼 뒤 CUDA Graph 재실행도 검증했다. 전체 실행을 GPU 공유 잠금으로 보호했고 Windows 지표는 연속 수집하지 않았다.

[실측 집계](summary.csv) · [Nsight 커널 결과](nsys-kernels.csv) · [정확도 로그](correctness.log)
