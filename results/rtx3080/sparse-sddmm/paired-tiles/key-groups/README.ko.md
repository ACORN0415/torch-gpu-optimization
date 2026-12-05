# RTX 3080 타일 기반 SDDMM의 키 블록 재사용

[English](README.md)

Ziggs는 마스크의 두 축에서 피연산자를 재사용할 기회를 제시한다. 이 실험에서는 기존 정적 Triton SDDMM을 열 방향으로 그룹화했다. 그룹 하나가 쿼리 블록 최대 4개에서 같은 키 블록을 재사용한다. 커널은 텐서 코어 내적의 두 피연산자와 그 차원, 적용할 특성 순열을 함께 맞바꾼다. 출력 위치를 조회할 때 타일 좌표를 전치해 모든 경로의 점수를 원래 CSR 순서로 반환한다. SIMT 에지 처리에는 기존 피연산자와 순서를 사용한다. 키 방향은 전용 자료형의 스케줄에 담아 `key_groups`로 전달한다. [Ziggs 논문(PACT 2026)](https://pact2026.github.io/program/papers/pact26-final141.pdf)

독립 타일, 쿼리 타일 쌍, 최대 4개 쿼리 타일 그룹, 최대 4개 키 타일 그룹을 비교했다. 모두 같은 마스크와 특성값, CSR 맵을 사용한다. 줄무늬 패턴 두 종류는 8블록 구간마다 타일 행 또는 열 하나가 활성화되는 서로 전치된 형태다. 직사각형 패턴 두 종류는 16블록 구간마다 타일 행 또는 열 세 개가 활성화되는 서로 전치된 형태다. `band`와 `uneven`은 앞선 실험의 패턴을 따른다. BF16 입력의 특성 수는 64와 128이고 점수는 FP32다. 크기와 패턴별로 독립 시드 세 개를 사용했다. 각 프로세스에서 CUDA Graph 재실행 50회씩을 한 배치로 묶어 7라운드 동안 방식을 번갈아 측정하고, 프로세스별 중앙값들의 중앙값을 구했다. 스케줄의 CPU 생성과 전송은 그래프 시간에서 제외했다. CPU 생성 시간과 스케줄 크기는 CSV에 기록했다. [이전 실험의 입력 패턴](../four-tiles/README.ko.md)

별도 검사에서는 홀수 차원의 직사각형 피연산자와 독립적인 특성 순열을 사용해 FP64 내적을 FP32로 변환한 값과 비교했다. FP16/BF16, 1/2/4타일 그룹, SIMT 잔여 작업, 입력을 바꾼 그래프 재실행을 모두 확인했다. RTX 3080, 드라이버 610.88, Nsight Systems 2025.5.2를 사용했다. 소스 커밋 `0b458f7`. 라이브러리 버전은 CSV에 있다.

```sh
for size in 1024 4096 8192; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --columns --size "$size" --seed "$seed" \
      --patterns query-stripe key-stripe band uneven query-rectangle key-rectangle --out "$size-$seed.csv"
  done
done
for pattern in key-rectangle query-rectangle; do
  for mode in quad key-quad; do
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
      -o "$pattern-$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --profile "$mode" --profile-pattern "$pattern"
  done
done
```

## 결과

CUDA Graph 시간의 단위는 µs다.

| 크기 | 패턴 | 특성 수 | 독립 타일 | 쿼리 쌍 | 쿼리 그룹 | 키 그룹 |
|---|---|---:|---:|---:|---:|---:|
| 1024 | band | 64 | 9.93 | 8.27 | 8.31 | 12.53 |
| 1024 | band | 128 | 9.61 | 9.38 | 9.46 | 12.62 |
| 1024 | key-rectangle | 64 | 8.64 | 8.50 | 8.15 | 9.85 |
| 1024 | key-rectangle | 128 | 8.40 | 8.07 | 8.09 | 9.22 |
| 1024 | key-stripe | 64 | 7.88 | 8.15 | 8.27 | 8.31 |
| 1024 | key-stripe | 128 | 8.42 | 8.42 | 8.19 | 8.40 |
| 1024 | query-rectangle | 64 | 8.56 | 8.52 | 8.46 | 9.63 |
| 1024 | query-rectangle | 128 | 8.35 | 8.77 | 8.52 | 9.77 |
| 1024 | query-stripe | 64 | 8.13 | 8.36 | 8.58 | 8.38 |
| 1024 | query-stripe | 128 | 8.40 | 8.52 | 8.25 | 8.50 |
| 1024 | uneven | 64 | 9.75 | 9.95 | 9.83 | 12.72 |
| 1024 | uneven | 128 | 11.38 | 11.30 | 11.04 | 12.82 |
| 4096 | band | 64 | 15.42 | 12.70 | 11.82 | 28.28 |
| 4096 | band | 128 | 20.79 | 14.66 | 13.11 | 30.82 |
| 4096 | key-rectangle | 64 | 9.56 | 9.69 | 9.65 | 12.31 |
| 4096 | key-rectangle | 128 | 11.57 | 9.95 | 9.83 | 13.37 |
| 4096 | key-stripe | 64 | 8.52 | 8.56 | 8.37 | 9.28 |
| 4096 | key-stripe | 128 | 8.21 | 8.97 | 9.15 | 9.38 |
| 4096 | query-rectangle | 64 | 11.04 | 9.42 | 9.42 | 12.33 |
| 4096 | query-rectangle | 128 | 12.10 | 9.65 | 9.48 | 13.33 |
| 4096 | query-stripe | 64 | 8.23 | 8.42 | 8.31 | 8.29 |
| 4096 | query-stripe | 128 | 8.50 | 8.36 | 8.52 | 9.61 |
| 4096 | uneven | 64 | 16.51 | 14.13 | 13.82 | 24.66 |
| 4096 | uneven | 128 | 21.87 | 17.22 | 17.51 | 28.04 |
| 8192 | band | 64 | 26.64 | 20.60 | 20.13 | 49.25 |
| 8192 | band | 128 | 34.47 | 23.41 | 22.98 | 52.22 |
| 8192 | key-rectangle | 64 | 12.51 | 11.27 | 11.71 | 22.18 |
| 8192 | key-rectangle | 128 | 14.05 | 12.51 | 12.60 | 22.06 |
| 8192 | key-stripe | 64 | 9.93 | 9.85 | 9.89 | 10.32 |
| 8192 | key-stripe | 128 | 9.46 | 10.03 | 10.26 | 10.69 |
| 8192 | query-rectangle | 64 | 12.27 | 9.71 | 9.85 | 17.72 |
| 8192 | query-rectangle | 128 | 14.17 | 12.64 | 12.12 | 20.77 |
| 8192 | query-stripe | 64 | 10.18 | 8.81 | 8.46 | 10.73 |
| 8192 | query-stripe | 128 | 9.61 | 9.44 | 9.79 | 11.63 |
| 8192 | uneven | 64 | 26.72 | 23.67 | 23.92 | 38.44 |
| 8192 | uneven | 128 | 33.59 | 29.29 | 29.55 | 45.28 |

키 그룹 구현은 크기·패턴·특성 수의 36개 조합 중 중앙값이 가장 낮은 조합이 없었다. 크기 4096, 특성 폭 128의 키 방향 직사각형에서 프로그램 수는 키 그룹 192개, 쿼리 그룹 512개였고, Nsight 커널 시간 중앙값은 각각 12.53 µs와 6.40 µs였다. 쿼리 방향 직사각형에서는 각각 11.68 µs와 5.15 µs였다. 이 캡처에서 두 방식 모두 호출당 커널 하나를 실행했다. 캡처로 확인한 것은 실행 구성과 GPU 실행 시간이며, 개별 어셈블리 명령이나 메모리 트랜잭션 하나에 비용을 귀속할 수는 없다. 기본값은 독립 타일 실행이다.

[키 그룹의 행 우선 누산](row-major/README.ko.md)
