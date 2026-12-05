# RTX 3080 희소 샘플 행렬곱 SDDMM

[English](README.md)

SDDMM은 CSR 패턴이 지정한 위치의 내적만 계산합니다. 비교 대상은 PyTorch CSR, 직접 샘플 내적, 밀도에 따라 Tensor Core와 SIMT를 함께 쓰는 경로입니다. 후속 실험에서는 쿼리·키 블록 재사용, 목적지 매핑의 저장량과 CPU 준비 비용을 측정했습니다. [기존 실험의 전체 표와 재현 정보](README.md)

- [쿼리 블록을 공유하는 타일 묶음](paired-tiles/README.ko.md)
- [키 그룹에서 행 우선 누산과 원래 CSR 순서 저장](paired-tiles/key-groups/row-major/README.ko.md)
- [Tensor Core 타일의 CSR 목적지 압축](compact-tile-map/README.ko.md)
- [압축 목적지를 직접 생성하고 CPU 버킷으로 집계](compact-tile-map/direct-plan/bucketed/README.ko.md)

[SDDMM 행 패널별 열 묶기](panel-local-keys/README.ko.md)

[고정 출력 버퍼와 SDDMM 실행 사전 바인딩](fixed-launch/README.ko.md)

[Tensor Core·SIMT 단일 그리드](tile-tail-grid/README.ko.md)

[BSMR·RCM·자연 행 순서 비교](row-order/README.ko.md)

[SIMT 출력 인덱스 압축](tail-destinations/README.ko.md)

[Tensor Core 타일의 열 비트맵 출력 맵](compact-tile-map/column-bitmap/README.ko.md)

[행 단위 INT8 SDDMM의 사전 양자화와 매번 양자화 비교](rowwise-int8/README.ko.md)

[GEMM·SpMM에서 SDDMM용 정렬 피처 직접 생성](producer-pitch/README.ko.md)
