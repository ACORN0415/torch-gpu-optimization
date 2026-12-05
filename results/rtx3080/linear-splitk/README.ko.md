# RTX 3080 결정적 Split-K 선형 연산

[English](README.md)

추론용 Triton 커널은 FP16·BF16 행렬곱의 K축을 연속 구간으로 분할합니다. 각 분할은 FP32 부분합을 만들고 별도 합산 커널이 정해진 순서로 더한 뒤 출력 dtype으로 변환합니다. 기본 비교에서는 PyTorch의 저정밀 누산 옵션을 비활성화했습니다. CUDA Graph는 이벤트로, eager 실행은 동기화된 벽시계로 측정했습니다. [기존 실험의 전체 표와 재현 정보](README.md)

- [GEMM 타일 순서와 행 타일 크기](tile-raster/README.ko.md)
- [빈 Split-K 분할 생략과 균등 분할 비교](compact-empty-splits/README.ko.md)
- [SIMT GEMV 가중치 행 정렬과 K 마스크 분리](simt-gemv/weight-pitch/README.ko.md)
- [정렬된 중간 출력을 쓰는 선형층과 GELU·잔차·bias 융합](tile-raster/row-tile-size/reduction-tile-size/pitched-operands/direct-output/README.ko.md)
- [Split-K 작업공간 재사용](tile-raster/row-tile-size/reduction-tile-size/pitched-operands/direct-output/bias-mlp/workspace-reuse/README.ko.md)

[CUTLASS 일반 GEMM, Split-K, Stream-K 직접 비교](cutlass/README.ko.md)

[한 번 실행하는 GEMV와 K 루프 파이프라인 비교](simt-gemv/prepared-crossover/README.ko.md)

[좁은 출력의 긴 K GEMV에서 8분할과 16분할 비교](simt-gemv/narrow-split-tuning/README.ko.md)

[SIMT GEMV에서 빈 분할과 단일 분할 합산 생략](simt-gemv/compact-empty-splits/README.ko.md)
