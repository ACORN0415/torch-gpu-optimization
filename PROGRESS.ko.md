# 개발 진행표

[English](PROGRESS.md)

아래 개발 단계의 실측은 RTX 3080에서 진행했습니다. RTX 4090에서는 히스토그램, 그룹 GEMM, MoE, 선형 및 희소 연산 일부를 추가로 측정했습니다. GPU와 측정 범위는 각 보고서에 기록했습니다. [RTX 4090 실측 보고서](results/rtx4090/README.md)

| 상태 | 개발 단계 | 확인한 내용 |
|---|---|---|
| 완료 | 고정 크기 히스토그램 | 18개 조건을 비교했습니다. 편향된 큰 입력에서 블록별 집계가 빨랐고, 입력을 바꾼 CUDA Graph 재실행도 통과했습니다. [측정 결과](results/rtx3080/histogram.csv) |
| 완료 | 그룹 행렬곱 스케줄 비교 | 같은 타일로 직접 탐색, GPU 타일 맵, 고정 CTA 방식을 비교했습니다. 세 경로 모두 GPU의 그룹 경계를 바꾼 뒤 정확히 재실행됐습니다. [CUDA Graph 결과](results/rtx3080/grouped-gemm-graph.csv) |
| 완료 | 토큰 읽기 융합 | 16,384개 배정의 대표 사례에서 기존 입력을 제외한 피크 할당량이 76 MiB에서 44 MiB로 줄었습니다. [시간 및 메모리](results/rtx3080/grouped-gemm-gather.csv) |
| 완료 | 라우팅된 전문가 순방향 연산 | GPU 라우팅 준비, 두 번의 전문가 행렬곱, SwiGLU, 가중 합산까지 측정했습니다. FP16·BF16 비교와 CUDA Graph 재실행을 통과했습니다. [시간 및 메모리](results/rtx3080/moe-forward.csv) |
| 완료 | 첫 번째 행렬곱에 SwiGLU 융합 | 동일한 64×128 타일의 1,024토큰·top-4 편향 사례에서 라우팅 준비를 포함해 409.43 µs에서 381.26 µs로 줄었고, 피크 할당량은 약 24 MiB에서 12 MiB로 줄었습니다. 융합 경로는 옵션으로 제공합니다. [시간 및 메모리](results/rtx3080/moe-forward-epilogue.csv) |

## 남은 검증

- [x] 라우팅, SwiGLU, 가중치, 데이터 타입, 출력 합산을 맞춰 vLLM과 비교. [RTX 3080 결과](results/rtx3080/moe-vllm.csv)
- [x] 동일 타일의 SwiGLU 융합 등 일부 전문가 연산을 RTX 4090에서 재측정. [RTX 4090 MoE 결과](results/rtx4090/README.md#moe-forward-and-routing)
- [ ] 추가 GPU에서 튜닝된 vLLM과 조건을 맞춰 비교하고, 더 많은 모델에서 전체 서빙 성능을 측정.
- [ ] 서버급 Hopper·Blackwell에서 실측. [오프라인 컴파일 결과](results/offline/histogram/compile-targets.csv)
- [x] 두 행렬곱의 타일을 별도로 탐색하고 미사용 입력 크기에서 검증. 선택한 조합은 입력 전체에 일반화되지 않았습니다. [검증 결과](results/rtx3080/moe-tile-validation.csv)

## 벤치마크 진행을 실시간으로 보기

저장소 루트에서 [실행 환경](README.ko.md#벤치마크-실행)을 준비한 후 아래 명령을 실행합니다.

```bash
mkdir -p results/local
cd results/local
../../.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench --epilogue | tee moe-forward-epilogue.log
```

각 조건이 끝날 때 입력 설정, 시간 중앙값(µs), 피크 할당량(바이트)이 터미널에 표시됩니다. 전체 결과는 `moe-forward-epilogue.csv`에도 저장됩니다.
