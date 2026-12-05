# RTX 4090 Split-K·CUTLASS·희소 어텐션 후속 검증

[English 및 전체 결과](README.md) · [재현 명령](reproduce.md)

`b777e2b` 기준으로 RTX 4090 한 장에서 각 실험을 독립 프로세스 3개로 반복했습니다. CUTLASS v3.8.0은 SM89 대상으로 빌드했습니다. 아래 수치는 CUDA Graph 지연의 중앙값이며, 어텐션의 eager 측정값과 원본 CSV는 전체 결과에 있습니다. 측정 중 다른 프로세스도 GPU를 사용했습니다. [GPU 사용률](telemetry.csv) · [후속 GPU 사용률](supplement-telemetry.csv)

- 활성 분할이 하나인 FP16 GEMM에서 중간 합을 출력으로 직접 쓰면 **3.77 → 2.25 µs**로 줄었고, FP32 작업공간 532,740바이트를 없앴습니다. 분할 균등화는 M=129, N=1025, K=2049에서 **25.22 → 38.44 µs**로 느려졌습니다. 축소 리덕션 폭의 차이는 전체 비교에서 0.12 µs 이내였습니다. [Split-K 원본 결과](README.md#deterministic-split-k-partitions)
- M=16의 기본 비교에서는 Triton Split-K가 **8.53 µs**, 가장 빠른 CUTLASS가 **10.89 µs**였습니다. M=512에서는 가장 빠른 CUTLASS가 **109.47 µs**, Triton이 **130.99 µs**였습니다. [CUTLASS 비교](README.md#cutlass-versus-triton)
- 혼합 마스크의 BF16 직접 출력은 별도 변환을 쓰는 경로보다 **9.62 → 7.90 µs**로 줄었고, 추가 PyTorch 할당량은 **1,646,592 → 548,864바이트**였습니다. SuiteSparse의 `bcsstk17` 마스크에서도 **21.85 → 19.78 µs**로 줄었습니다. QK 타일 32가 가변 키 합성 마스크와 `bcsstk17`에서 가장 낮은 Graph 중앙값을 기록했습니다. [어텐션 비교](README.md#hybrid-csr-attention)
