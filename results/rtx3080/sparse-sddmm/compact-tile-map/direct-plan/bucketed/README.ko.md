# 크기가 제한된 히스토그램으로 압축 SDDMM 계획의 타일 그룹화

[English](README.md)

`make_hybrid_plan(..., compact_mapping=True, bucket_tiles=True)`는 CPU 히스토그램으로 인코딩된 타일 ID별 개수를 센다. 전체 타일 격자의 칸 수가 CSR 항목 수 이하일 때 이 경로를 사용하고, 더 큰 격자에서는 정렬로 그룹화한다. 최솟값 축소 연산으로 타일별 첫 CSR 위치를 기록한 뒤 이 위치에 따라 밀집 타일 목록을 정렬한다. 안정 정렬을 사용해 각 SIMT 잔여 타일 내부의 순서를 보존한다. 밀집 타일이 하나도 없을 때는 원래 CSR 순서를 그대로 사용한다. 출력 위치 맵을 포함해 완성된 계획은 정렬 방식과 일치한다.

두 방식 모두 압축 맵을 직접 생성하도록 설정하고 CPU 생성 시간을 비교했다. 서로 다른 시드의 프로세스 세 개에서 방식별 계획 생성을 7회씩 번갈아 측정했다. 장치 업로드는 측정에서 제외했다. 별도 실행에서 `tracemalloc`으로 Python과 NumPy에서 추적한 할당량의 최댓값을 기록했다. 이 값에는 프로세스 RSS, 장치 할당, 추적되지 않는 할당기 메모리가 포함되지 않는다. 버킷 방식의 시간 측정에 사용한 모든 입력은 타일 격자 크기 조건을 충족했다. 별도 검사에서는 희소 입력의 정렬 경로, 크기 조건을 만족하면서 모든 항목을 SIMT로 처리하는 입력, 두 가지 잔여 항목 순서, 순열, 부분 타일, 입력을 바꾼 CUDA Graph 재실행을 확인했다.

CPU 환경은 AMD Ryzen 5 5600, Python 3.10.12, NumPy 2.2.6, PyTorch 2.14.1+cu126이다. GPU 검증에는 RTX 3080, 드라이버 610.88, Nsight Systems 2025.5.2를 사용했다. 소스 커밋 `be3112c`.

```sh
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --validate
for size in 4096 8192 16384; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --grouping --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for mode in sort bucket; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --profile "$mode"
done
```

## 결과

서로 다른 시드로 실행한 독립 프로세스 세 개의 중앙값을 표시했다.

| 크기 | 패턴 | 정렬(ms) | 버킷(ms) | 정렬 최대 추적 메모리(MiB) | 버킷 최대 추적 메모리(MiB) |
|---|---|---:|---:|---:|---:|
| 4096 | band | 25.76 | 19.76 | 26.57 | 17.03 |
| 4096 | mixed | 22.76 | 15.35 | 19.00 | 11.51 |
| 4096 | partial-tiles | 29.96 | 21.10 | 23.25 | 15.03 |
| 4096 | reversed-band | 32.98 | 21.95 | 28.58 | 19.05 |
| 8192 | band | 42.35 | 30.84 | 53.13 | 36.06 |
| 8192 | mixed | 34.96 | 29.22 | 38.24 | 25.03 |
| 8192 | partial-tiles | 44.09 | 36.66 | 46.50 | 32.06 |
| 8192 | reversed-band | 58.26 | 37.25 | 57.16 | 40.10 |
| 16384 | band | 77.22 | 58.89 | 106.25 | 80.13 |
| 16384 | mixed | 60.31 | 52.18 | 76.74 | 58.07 |
| 16384 | partial-tiles | 79.50 | 62.29 | 93.00 | 72.13 |
| 16384 | reversed-band | 115.43 | 75.04 | 114.32 | 88.19 |

크기 16384의 `band` 마스크에서 계획 생성 시간은 77.22 → 58.89 ms, 최대 추적 메모리는 106.25 → 80.13 MiB였다. 두 플래너는 동일한 장치 메타데이터를 생성한다. 크기 8192, 특성 폭 128의 GPU 프로파일에서 두 방식 모두 같은 커널 하나를 실행했고 시간 중앙값은 정렬 18.40 µs, 버킷 18.37 µs였다. 이 변경은 CPU 준비 단계에 적용한다. 버킷 그룹화는 명시적으로 선택한다.
