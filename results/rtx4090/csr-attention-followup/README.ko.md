# RTX 4090 CSR 어텐션 후속 검증

[English 및 전체 결과](README.md) · [재현 명령](reproduce.md)

`main`의 `da87cff` 기준으로 공개 및 합성 CSR 마스크를 공유 RTX 4090에서 측정했습니다. 같은 입력과 조건의 CUDA Graph 지연을 비교했습니다. [GPU 사용률](telemetry.csv) · [입력 체크섬](fixtures.sha256)

- **긴 행 자동 스케줄**은 경로가 바뀐 공개 6건에서 모두 빨랐고, 지연 감소 중앙값은 **35.31%**였습니다. 짧은 행 QK 타일 32는 기본 비교 32건 중 21건에서 개선됐지만, 감소 중앙값은 **0.28%**였습니다. [행 스케줄 결과](README.md#short-row-qk-tiles-and-long-row-online-attention)
- **CTA 재배치**의 cutoff 128은 공개 마스크 24건 모두에서 개선됐습니다. 긴 행이 17개인 합성 마스크에서는 중앙값 기준 **9.35%** 느렸습니다. **QK 꼬리 분리**는 기본 36건 중 35건에서 빨랐고, 감소 중앙값은 **4.84%**였습니다. [CTA·QK 결과](README.md#cta-placement-and-tensor-core-qk-tail-peeling)
- **Packed QKV 직접 입력**은 2,048행 합성 조건에서 V만 복사하는 경로보다 **11.38 → 10.27 µs**로 줄었습니다. Nsight에서 V 복사 커널이 호출당 1개에서 0개로 줄었습니다. [QKV 결과](README.md#pitched-projections-and-packed-qkv)

피치 어텐션·replay 56건, CTA 재배치 8건, 잘못된 입력 14건을 검증했습니다. [정확도 로그](correctness.log)
