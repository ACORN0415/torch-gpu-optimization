# 압축 SDDMM 계획 직접 생성

[English](README.md)

`make_hybrid_plan(..., compact_mapping=True)`는 기존 CSR 타일 계획에 `compact_tile_mapping`을 적용할 때와 동일한 표현을 직접 생성한다. 열 순열이 없는 완전한 타일은 출력 위치 256개짜리 표를 만들지 않고 행 시작 위치를 사용한다. 열을 재배열했을 때 원래 열 번호가 감소하면 압축할 수 없고, 연속해서 증가하면 압축할 수 있다. 증가하지만 간격이 있으면 실제 CSR 출력 위치를 확인한다. 혼합 계획은 압축 타일과 명시적 타일을 각각 최종 오프셋에 바로 쓴다. 압축하면 상주 메모리가 늘어나는 경우 두 생성 방식 모두 명시적 맵을 유지한다.

CPU 벤치마크는 워밍업 후 후처리 변환까지 포함한 전체 계획 생성 시간을 측정하고 장치 전송은 제외한다. 서로 다른 시드의 프로세스 세 개에서 각 방식을 7회씩 번갈아 측정했다. 별도 실행에서는 `tracemalloc`으로 NumPy 할당을 포함해 Python과 등록된 할당기에서 추적한 전체 생성 과정의 최대 메모리를 기록했다. 프로세스 RSS, 장치 메모리, 누적 할당량은 이 값에 포함되지 않는다. 두 방식이 생성한 계획 텐서의 자료형과 내용이 같은지 검사했다. 간격이 있는 오름차순 열, 홀수 차원, 순열, 두 가지 SIMT 나머지 항목 순서, 입력을 바꾼 CUDA Graph 재실행도 검사했다.

Nsight Systems에서는 크기 8192, 특성 폭 128인 동일한 BF16 `band` 입력과 동일한 4타일 스케줄로 32회 호출했다. 이 프로파일은 계획 생성 후 GPU 동작을 비교하며, 플래너 지연 시간은 CPU 측정에서 확인한다. RTX 3080, 드라이버 610.88, Nsight Systems 2025.5.2를 사용했다. 소스 커밋 `d2c4c65`.

```sh
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --validate
for size in 4096 8192 16384; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for mode in post direct; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --profile "$mode"
done
```

## 결과

독립 프로세스 세 개에서 각각 중앙값을 구한 뒤, 그 세 값의 중앙값을 표시했다.

| 크기 | 패턴 | 후처리 변환(ms) | 직접 생성(ms) | 후처리 최대 추적 메모리(MiB) | 직접 생성 최대 추적 메모리(MiB) |
|---|---|---:|---:|---:|---:|
| 4096 | band | 32.99 | 25.81 | 26.57 | 26.57 |
| 4096 | mixed | 27.24 | 18.24 | 19.00 | 19.00 |
| 4096 | partial-tiles | 35.65 | 30.06 | 23.25 | 23.25 |
| 4096 | reversed-band | 36.82 | 35.14 | 28.58 | 28.58 |
| 8192 | band | 51.12 | 41.92 | 53.13 | 53.13 |
| 8192 | mixed | 40.50 | 29.58 | 38.24 | 38.24 |
| 8192 | partial-tiles | 53.28 | 44.87 | 46.50 | 46.50 |
| 8192 | reversed-band | 62.20 | 61.07 | 57.16 | 57.16 |
| 16384 | band | 96.55 | 78.76 | 106.25 | 106.25 |
| 16384 | mixed | 70.57 | 56.98 | 76.74 | 76.74 |
| 16384 | partial-tiles | 92.70 | 78.37 | 93.00 | 93.00 |
| 16384 | reversed-band | 122.20 | 117.63 | 114.32 | 114.32 |

크기 16384에서 직접 생성은 `band`와 `mixed`의 계획 생성 시간 중앙값을 각각 약 18%, 19% 줄였다. 전체를 압축할 수 있는 맵에서는 임시 비압축 표가 사라지지만 두 방식 모두 전체 에지를 그룹화하는 작업 공간을 만든다. 이번 측정에서 전체 생성 과정의 최대 추적 메모리와 완성된 계획의 상주 바이트 수는 두 방식에서 사실상 같았다. Nsight의 커널 시간 중앙값은 후처리 변환 18.08 µs, 직접 생성 18.27 µs였다. 직접 생성은 명시적으로 선택하며 GPU 경로에 전달되는 텐서는 바이트 단위로 같다.

[크기가 제한된 히스토그램을 이용한 타일 그룹화](bucketed/README.ko.md)
