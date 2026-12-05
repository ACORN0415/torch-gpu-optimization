# RTX 4090 SDDMM·SpMM 후속 검증

[English 및 전체 결과](README.md) · [재현 명령](reproduce.md)

RTX 4090 한 장에서 SDDMM 피치·INT8·비트맵, Q/K 투영, 좁은 CSR SpMM, IEEE 타일을 검증했습니다. 다른 CUDA 작업과 GPU를 공유했으므로 지연은 같은 실험 안의 대응 조건끼리 비교했습니다. [GPU 사용률](telemetry.csv)

- **GEMM→SDDMM 직접 피치 출력**은 `bcsstk17` 폭 79에서 **71.02 → 31.40 µs**였고, 별도 반복에서는 **39.91 → 31.24 µs**였습니다. 폭 257은 반복 측정에서 연속 배치가 앞섰습니다. Nsight에서 복사 경로는 호출당 복사 커널 두 개를 실행했고 직접 경로는 0개였습니다. [피치 결과](README.md#gemm-and-spmm-producers-writing-pitched-features)
- **INT8 SDDMM**은 `bcsstk17` 폭 512에서 부동소수점 **73.90 µs**, 미리 양자화한 INT8 **22.90 µs**, 매 호출 양자화 **73.40 µs**였습니다. 비트맵은 `bcsstk17`의 전체 계획을 **3,450,046 → 2,318,478바이트**로 줄였습니다. [INT8 결과](README.md#rowwise-int8-and-fused-input-packing) · [비트맵 결과](README.md#bitmap-destinations-and-cpu-plan-preparation)
- **CSR SpMM**은 SM89에서 같은 FP16 또는 BF16 dtype을 쓰는 출력 폭 1–4에 폭 맞춤 타일을 적용했습니다. 공개 API 재측정에서 기존 타일보다 80개 조건 모두 빨랐고, CUDA Graph 지연 감소 중앙값은 **43.05%**였습니다. FP64 및 변경 입력 replay 검사도 통과했습니다. [CSR 결과](README.md#csr-spmm-residual-codecs-and-ieee-linear)
- **공유 입력 Q/K 투영**은 최신 `main`의 `9c312a6`에서 측정했습니다. Packed GEMM이 기본 비교 48건 모두에서 두 GEMM보다 빨랐고, `bcsstk17` 대표 BF16 조건은 **27.70 → 21.34 µs**였습니다. [Q/K 결과](README.md#qk-projection-before-sddmm)
