# RTX 3080에서 공식 TileSpMM과 Triton SpMM 비교

[English](README.md)

TileSpMM은 행 타일 크기를 달리해 Tensor Core로 SpMM을 계산합니다. 논문 저자의 FP16 CUDA 커널을 SM86용으로 빌드하고 타일 선택과 튜닝은 그대로 사용했습니다. 측정용 CUDA Graph는 매 재생마다 출력 초기화를 먼저 실행하고 기존 계산을 원래 스트림에 배치합니다. 원본 타이머에서처럼 같은 출력에 계속 누적하지 않고, 독립된 FP32 결과 하나를 만드는 시간을 측정했습니다. [TileSpMM 논문](https://doi.org/10.1145/3832810.3832918) · [고정 버전 구현](https://github.com/SuperScientificSoftwareLaboratory/TileSpMM/tree/1985f7a89ba2b08b6ab5c10754be1ea7576743d7)

두 경로는 같은 CSR 좌표와 순서를 사용하고, 원본의 glibc `srand(1325)`를 재현해 같은 FP16 피연산자를 만들었습니다. 누산과 출력은 FP32입니다. 원본 커널용 Matrix Market 파일의 행렬 크기와 비영 원소 수를 대조했습니다. TileSpMM은 마지막 그래프 재생 출력을 cuSPARSE와 비교합니다. Triton은 CPU FP64 CSR 결과를 기준으로 실행을 확인하고, 입력을 바꾼 뒤 그래프를 다시 재생해 검증했습니다.

TileSpMM은 프로세스마다 CUDA Graph를 1,000회 재생해 평균을 구합니다. Triton은 50회 재생하는 묶음 9개를 교차 측정합니다. cuSPARSE는 원본 C++의 일반 호출을 CUDA 이벤트로 측정한 참고값입니다. 준비와 가중치 패킹은 재생 시간에서 제외했습니다. 프로세스 3개는 원본과 맞추기 위해 같은 입력 시드를 사용했습니다.

RTX 3080, 드라이버 610.88, CUDA 12.6.85, PyTorch 2.14.1+cu126, Triton 3.8.0, 벤치마크 소스 `3426d99`, `b8399c2`에서 측정했습니다.

## 결과

단위는 µs이며 중앙값입니다. TileSpMM과 Triton은 CUDA Graph 재생, cuSPARSE는 일반 CUDA 호출을 사용했습니다.

| CSR 입력 | 출력 열 | TileSpMM | Triton 압축 맵 | Triton 사전 패킹 | Triton CSR | cuSPARSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 64 | 18.68 | **17.39** | 17.45 | 43.58 | 71.09 |
| ca-GrQc | 64 | 26.82 | **25.48** | 25.62 | 26.19 | 41.36 |
| p2p-Gnutella31 | 32 | 45.93 | 40.49 | 41.02 | **38.81** | 55.08 |

세 입력 모두에서 가장 빠른 Triton 구성의 그래프 재생 중앙값이 TileSpMM보다 낮았습니다. p2p-Gnutella31의 초기 측정에서는 64열 Triton 타일이 55.07µs, TileSpMM이 45.92µs였습니다. 실제 출력 너비에 맞는 32열 타일로 다시 측정하자 Triton CSR 중앙값이 38.81µs로 줄었습니다. 이 마스크에는 Triton 계획이 선택한 Tensor Core 윈도우가 없었습니다. 64열 타일의 원본 결과도 남겼습니다.

Nsight에서 TileSpMM이 모든 그래프 재생 전에 출력을 초기화하는 것을 확인했습니다. p2p-Gnutella31의 초기화와 계산 커널 중앙값은 각각 12.26µs와 31.49µs였습니다. Triton은 커널 하나를 실행했고, 32열 타일의 중앙값은 41.75µs로 별도 캡처한 64열 타일의 60.72µs보다 짧았습니다. bcsstk17에서 TileSpMM의 여러 커널은 초기화 뒤 서로 겹쳐 실행될 수 있으므로 커널별 시간을 더해 전체 지연시간으로 해석하지 않았습니다.

[bcsstk17](https://sparse.tamu.edu/HB/bcsstk17) · [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html) · [p2p-Gnutella31](https://snap.stanford.edu/data/p2p-Gnutella31.html) · [Nsight](profile/)

[재현 명령](README.md#reproduce)
