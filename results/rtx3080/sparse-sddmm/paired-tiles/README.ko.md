# RTX 3080에서 SDDMM 쿼리 타일 재사용

[English](README.md)

Ziggs는 어텐션 블록을 그룹화하고 공유 메모리에서 양쪽 피연산자를 재사용하도록 스케줄을 구성한다. 이 실험은 같은 쿼리를 재사용하는 방식을 기존 Triton 하이브리드 SDDMM에 적용했다. 쿼리 블록이 같은 16×16 타일 두 개를 하나의 16×32 텐서 코어 타일로 처리해 쿼리를 한 번만 읽는다. 두 타일의 키 열은 서로 떨어져 있어도 된다. 각 점수는 기존 맵이 가리키는 원래 CSR 위치에 저장한다. 짝이 없는 타일은 같은 커널 안의 16×16 경로를 사용한다. 두 방식의 SIMT 에지 처리와 해당 커널 실행은 동일하다. 계획은 행을 원래 순서대로 그룹화하고 필요하면 두 열로 된 타일 쌍 목록을 추가한다. [Ziggs 논문(PACT 2026)](https://pact2026.github.io/program/papers/pact26-final141.pdf)

크기 1024, 4096, 8192에서 시드 세 개를 별도 프로세스로 실행했다. BF16 입력의 특성 폭은 64와 128이고 출력 점수는 FP32다. `band`에는 블록 행마다 서로 이웃한 밀집 타일 8개가 있다. `mixed`는 밀집 타일 5개를 무작위로 고르고 행마다 후보 에지를 8회 추가로 뽑는다. `singleton`에는 블록 행마다 밀집 타일이 1개 있다. 밀집 타일 분류기, 입력 특성, 출력 순서, 기준값은 두 방식이 공유한다. CUDA Graph 재실행 50회씩을 한 배치로 묶어 7라운드 동안 방식을 번갈아 측정했다. 계획 생성과 업로드는 그래프 시간에서 제외했다. CSV에는 CPU에서 쌍 목록을 만드는 시간과 추가 바이트 수도 기록했다. 두 방식의 출력 점수 개수는 같다.

별도 검사에서는 FP16/BF16, 홀수 특성 폭과 차원, 특성 순열, 짝이 있는 타일과 단독 타일, 혼합 마스크와 SIMT 전용 마스크, 입력을 바꾼 CUDA Graph 재실행을 확인했다. 전체 측정에서는 선택한 위치의 FP64 내적을 FP32로 변환해 각 방식의 출력과 독립적으로 비교했다. RTX 3080, 드라이버 610.88, Nsight Systems 2025.5.2를 사용했다. 소스 커밋 `d440b0f`. 라이브러리 버전은 CSV에 있다.

```sh
for size in 1024 4096 8192; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for mode in independent paired; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --profile "$mode"
done
```

## 결과

CUDA Graph 시간(µs)은 독립 프로세스 세 개에서 얻은 중앙값들의 중앙값이다.

| 크기 | 패턴 | 특성 폭 | 독립 타일 | 타일 쌍 | 타일 쌍이 빨랐던 시드 |
|---|---|---:|---:|---:|---:|
| 1024 | band | 64 | 10.01 | 8.81 | 3/3 |
| 1024 | band | 128 | 9.85 | 9.32 | 3/3 |
| 1024 | mixed | 64 | 10.26 | 9.79 | 3/3 |
| 1024 | mixed | 128 | 11.12 | 11.02 | 2/3 |
| 1024 | singleton | 64 | 8.46 | 8.64 | 1/3 |
| 1024 | singleton | 128 | 8.27 | 8.42 | 1/3 |
| 4096 | band | 64 | 15.18 | 12.49 | 3/3 |
| 4096 | band | 128 | 20.37 | 14.44 | 3/3 |
| 4096 | mixed | 64 | 17.00 | 14.91 | 3/3 |
| 4096 | mixed | 128 | 21.91 | 18.86 | 3/3 |
| 4096 | singleton | 64 | 8.13 | 8.27 | 1/3 |
| 4096 | singleton | 128 | 8.64 | 9.07 | 1/3 |
| 8192 | band | 64 | 27.03 | 20.48 | 3/3 |
| 8192 | band | 128 | 34.34 | 23.65 | 3/3 |
| 8192 | mixed | 64 | 30.82 | 27.32 | 3/3 |
| 8192 | mixed | 128 | 38.15 | 32.77 | 3/3 |
| 8192 | singleton | 64 | 9.75 | 9.99 | 1/3 |
| 8192 | singleton | 128 | 9.95 | 10.94 | 0/3 |

크기 4096, 특성 폭 128인 `band` 마스크에서 Nsight Systems는 두 방식 모두 호출당 CUDA 커널 하나를 기록했다. 32회 호출의 커널 시간 중앙값은 18.32 → 13.31 µs였다. 독립 타일 프로그램 2048개를 타일 두 개씩 처리하는 프로그램 1024개로 바꾸는 데 추가 스케줄 메타데이터 8 KiB를 사용했다. 모든 타일이 단독이면 쌍을 구성하는 비용이 추가되므로 이 스케줄은 명시적으로 제공한 경우에만 사용한다. 측정 범위는 합성 마스크를 사용한 정적 SDDMM 단계다.

[프로그램당 최대 4개 타일의 쿼리 재사용](four-tiles/README.ko.md)

[원래 CSR 출력 순서를 유지하며 키 축으로 재사용](key-groups/README.ko.md)
