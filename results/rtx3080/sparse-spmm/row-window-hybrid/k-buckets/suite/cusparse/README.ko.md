# Triton과 cuSPARSE의 동일 조건 SpMM 비교

[English](README.md)

cuSPARSE 대조군은 네이티브 CSR SpMM API를 직접 호출합니다. Triton과 같은 0 기반 int32 CSR 인덱스와 행 우선 FP16·BF16 입력을 사용하고, FP32로 계산해 FP32로 출력합니다. alpha=1, beta=0입니다. cuSPARSE는 행 우선에 맞춘 CSR ALG2, CSR ALG3, 전처리를 한 CSR ALG3를 비교했습니다. 모든 CUDA Graph 재생이 끝날 때까지 대조군별 디스크립터와 작업 버퍼를 유지합니다. 순위 집계는 나머지 시드로 Triton과 cuSPARSE의 최속 설정을 각각 고른 뒤, 선택에 사용하지 않은 시드에서 두 설정을 비교합니다. [cuSPARSE SpMM API](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparsespmm)

GPU 재생 지연시간과 준비 시간을 별도로 기록했습니다. FP64 기준값과 입력 변경 후 재생도 검증했습니다. CSV의 `bytes`는 cuSPARSE 행에서는 라이브러리가 알려준 외부 GPU 작업 공간이며, Triton 행에서는 별도로 저장한 플랜 크기입니다. 공통 CSR 입력, 밀집 입력, 출력 버퍼는 양쪽에서 제외했습니다. 타일과 잔여 행 개수는 Triton 플랜의 구조를 설명합니다. [재현 명령](README.md)

## RTX 3080 측정 결과

cuSPARSE 12.5.4, PyTorch 2.14.1+cu126, NVIDIA 드라이버 610.88에서 실행했습니다. 동일 입력 실험 144건에서 10가지 방식을 각각 9회 측정했습니다. 1,440개 방식별 결과의 FP64 기준 최대 초기 절대오차는 9.92e-5였고, 입력 변경 후 CUDA Graph 재생도 모두 통과했습니다. 행렬·출력 폭·자료형 조합 48개 중 30개는 Triton이 검증 시드 세 개 모두에서 이겼고, 14개는 cuSPARSE가 모두 이겼습니다. 나머지 네 조합은 시드에 따라 승자가 달랐습니다.

| 행렬·자료형·출력 폭 | Triton 중앙값 (µs) | cuSPARSE 중앙값 (µs) | Triton 검증 시드 승리 |
| --- | ---: | ---: | ---: |
| mixed-k 1537×2048, BF16, 67 | 4.03 | 11.23 | 3/3 |
| bcsstk17, FP16, 64 | 14.59 | 24.22 | 3/3 |
| ca-GrQc, FP16, 128 | 51.68 | 27.17 | 0/3 |
| ca-HepTh, FP16, 128 | 186.98 | 163.94 | 1/3 |
| wiki-Vote, FP16, 67 | 88.83 | 23.97 | 0/3 |

중앙값은 시드 세 개 전체에서 선택한 최속 설정의 값입니다. 승리 횟수는 방식 선택에 사용하지 않은 시드끼리 비교해 별도로 계산했습니다. [비교 CSV](library-comparison.csv) · [원본 데이터](raw/) · [소스와 입력 해시](manifest.json)

별도 Nsight Systems 캡처에서 bcsstk17은 Triton 15.15 µs, cuSPARSE 24.87 µs였고, ca-GrQc는 Triton 44.10 µs, cuSPARSE 29.06 µs였습니다. 두 입력 모두 방식당 커널 한 개를 실행했습니다. wiki-Vote 폭 67에서 Triton 커널은 53.27 µs였고 cuSPARSE는 중앙값 3.04·5.57·17.89 µs인 커널 세 개를 실행했습니다. [Nsight Systems 요약](profile/)
