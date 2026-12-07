# RTX 3080 희소-밀집 행렬곱 SpMM

[English](README.md)

기존 FP32 실험은 행 길이와 분포가 서로 다른 CSR 입력에서 PyTorch CUDA CSR과 Triton 행 단위 경로를 비교합니다. 후속 FP16 실험은 2:4 텐서 코어 경로와 비정형 잔여 CSR을 조합하고, 잔여 커널의 저장 형식과 실행 비용을 측정합니다. [기존 실험의 전체 표와 재현 정보](README.md)

- [FP16 가중치 분할과 cuSPARSELt](weight-split/README.ko.md)
- [정렬된 2:4 출력에 잔여 CSR을 직접 융합](weight-split/fused-residual/README.ko.md)
- [잔여 타일 크기와 주소 계산, 패킹 비교](weight-split/fused-residual/tiles/README.ko.md)

[독립 SpMM을 CUDA Graph로 재생한 공식 TileSpMM 비교](tilespmm/README.ko.md)

[CSR SpMM 짧은 행 묶음 처리](packed-short-rows/README.ko.md)

[출력 폭이 작은 SpMM의 COO 간선 분할](skinny-coo-grid/README.ko.md)

[고정 CSR 반복 실행의 측정 기반 경로 선택](prepared-tuning/README.ko.md)

[부호 없는 압축 CSR 열 인덱스](compact-column-ids/README.ko.md)

[Tensor Core K 패딩 축소 및 로드 밸런싱 실험](row-window-hybrid/k-buckets/suite/README.ko.md)

[긴 CSR 행의 K 타일 확대와 다중 CTA 분할](row-window-hybrid/long-rows/README.ko.md)

[연속 빈 행을 통합 그리드에서 초기화](row-window-hybrid/empty-runs/README.ko.md)

[고정 버퍼 실행 바인딩과 호스트 제출 시간 단축](row-window-hybrid/launch-binding/README.ko.md)

[BlockSmith FP16 저자 코드 재현](blocksmith/README.ko.md)

[CSR을 변환하지 않고 행을 묶는 경로](natural-csr/README.ko.md)에서 GPU 행 묶기, 기존 CSR과 cuSPARSE를 비교했습니다.
