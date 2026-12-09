# PyTorch GPU 최적화

[![CI](https://github.com/ACORN0415/torch-gpu-optimization/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ACORN0415/torch-gpu-optimization/actions/workflows/ci.yml)

[English](README.md) · [개발 진행표](PROGRESS.ko.md)

PyTorch와 Triton으로 GPU 커널을 구현하고 재현 가능한 벤치마크로 비교합니다. GPU 스케줄링, 희소 선형대수와 CSR Attention, 융합·양자화 커널을 사용한 MoE 추론을 다룹니다.

## 주요 결과

| 분야 | 구현과 검증 범위 |
| --- | --- |
| GPU 스케줄링 | GPU에서 그룹 경계를 읽는 그룹 GEMM, 토큰 읽기 융합, Split-K를 비교했습니다. 빠른 스케줄은 입력 크기에 따라 달라집니다. [그룹 GEMM 실험](results/rtx3080/grouped-gemm-schedule/README.md) · [RTX 4090 Split-K](results/rtx4090/splitk-attention-followup/README.ko.md) |
| 희소 연산 | CSR SpMM·SDDMM, Tensor Core 창과 잔여 CSR 행을 결합한 Attention, 묶음 QKV를 구현했습니다. 혼합 스케줄, V 타일링과 CTA 배치는 선택 가능한 실험 경로입니다. [RTX 4090 CSR Attention](results/rtx4090/csr-attention-followup/README.ko.md) |
| AI 추론 | MoE 전문가 융합, INT8·INT4 실험, Granite 디코드를 검증했습니다. 전문가 순방향 측정에서는 임시 할당량이 줄었고 속도는 토큰 수와 라우팅에 따라 달랐습니다. [RTX 3080 vLLM 비교](#rtx-3080에서-vllm과-비교) · [RTX 4090 Granite 디코드](results/rtx4090/granite-decode/README.md) |

Python·Triton 경로는 설치된 PyTorch에서 실행합니다. 네이티브 CUDA 비교 구현은 각 실험의 빌드 안내를 따릅니다. 대부분 순방향 연산을 검증했으며 실험 경로는 주로 명시적 옵션으로 제공합니다. [RTX 4090 실측](results/rtx4090/README.md) · [개발 진행표와 남은 검증](PROGRESS.ko.md)


## 저장소 구조

[src/torch_gpu_optimization](src/torch_gpu_optimization)에 Python과 CUDA 소스를 모았습니다. 커널, 벤치마크, 검증 코드는 주제별 패키지를 사용합니다.

각 주제 폴더의 최상위에는 커널과 실행 계획 코드가 있습니다. 성능 측정과 프로파일링은 `benchmarks/`, 정확도 검증은 `checks/`에서 실행합니다. `linear/`, `sparse/spmm/`, `sparse/sddmm/`의 `native/`에는 CUDA 소스와 비교 도구가 있습니다. 특정 실험의 재현 스크립트는 해당 측정 결과와 함께 둡니다.

| 폴더 | 내용 |
| --- | --- |
| [`linear/`](src/torch_gpu_optimization/linear) | Linear, GEMV, Split-K, GELU, INT8, CUTLASS 비교 |
| [`grouped/`](src/torch_gpu_optimization/grouped) | 그룹 GEMM과 스케줄링, 초기 참조 구현 |
| [`moe/`](src/torch_gpu_optimization/moe) · [`granite/`](src/torch_gpu_optimization/granite) | MoE 라우팅·결합·양자화와 Granite 실모델 |
| [`sparse/`](src/torch_gpu_optimization/sparse) | SpMM, SDDMM, 희소 어텐션과 희소 가중치 |
| [`normalization/`](src/torch_gpu_optimization/normalization) · [`probes/`](src/torch_gpu_optimization/probes) | RMSNorm, 히스토그램, CUDA Graph 및 GPU 검사 |
| [`scripts/`](scripts) | 히스토그램과 Granite 실행 스크립트 |
| [`docs/grouped/`](docs/grouped) | 그룹 GEMM 설계와 참조 구현 문서 |
| [`results/`](results) | GPU별 원본 결과, 오프라인 컴파일 결과, 프로파일과 실험별 재현 스크립트 |

저장소 루트에서 아래 환경을 설정한 뒤 README의 `python -m` 명령을 실행합니다. 활성화한 환경에 `python -m pip install -e . --no-deps`로 소스를 설치해도 됩니다. GPU별 PyTorch·Triton 의존성은 각 실험의 안내에 맞춥니다.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite --help
python -m torch_gpu_optimization.grouped.checks.grouped_gemm_test
```

CI는 GPU가 없는 GitHub 러너에서 실행합니다. 모든 Python 파일의 구문과 정의되지 않은 이름, CPU 전용 PyTorch·Triton 환경에서의 설치와 모듈 import, Triton CPU 인터프리터로 실행하는 그룹 GEMM 참조 구현의 FP16 검증, 문서의 상대 링크를 검사합니다. CUDA 커널의 실행 결과와 BF16·CUDA Graph 경로, 네이티브 CUDA 소스 빌드, 벤치마크 수치는 검사하지 않습니다. 이 항목은 GPU에서 `checks/`와 `benchmarks/`를 실행해 확인합니다.

## 고정 크기 히스토그램

`fixed_histogram`은 NVIDIA GPU의 1차원 CUDA int64 라벨 텐서를 받아 버킷별 개수를 셉니다. 버킷 수는 2부터 1,024까지 2의 거듭제곱을 지원합니다. 범위 밖 라벨은 제외하고, 지정한 길이의 int64 텐서를 반환합니다.

Triton 커널은 GPU 블록마다 부분 히스토그램을 만들고 PyTorch가 GPU에서 결과를 합산합니다. 출력 길이를 미리 알기 때문에 입력의 최솟값과 최댓값을 CPU로 읽는 과정이 필요 없습니다. 입력 4,194,304개와 버킷 1,024개 조건에서 부분 결과 버퍼는 8 MiB입니다.

### 벤치마크 실행

Linux, Python 3.10, PyTorch 2.14.1+cu126, Triton 3.8.0에서 검증했습니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
bash scripts/probes/run_histogram.sh results/local
.venv/bin/python -m torch_gpu_optimization.probes.compile_targets
```

### RTX 3080 결과

시간은 동일한 GPU 입력으로 동기화된 호출을 반복한 뒤, 배치별 호출당 시간의 중앙값을 구했습니다. Python 실행 요청과 텐서 할당 비용이 포함됩니다.

| 입력 개수 | 버킷 | 분포 | `torch.bincount` | 고정 범위 `torch.histc` | Triton |
|---:|---:|---|---:|---:|---:|
| 4,194,304 | 1,024 | 균등 | 272.6 µs | 73.9 µs | 157.4 µs |
| 4,194,304 | 64 | 약 90%가 한 버킷에 집중, 섞인 순서 | 1,225.0 µs | 951.4 µs | 153.3 µs |
| 4,194,304 | 1,024 | 약 90%가 한 버킷에 집중, 섞인 순서 | 1,481.8 µs | 1,231.7 µs | 176.5 µs |

18개 조건에서 네 구현의 결과가 일치했습니다. `histc`는 상한값을 포함하므로 비교에는 범위 안의 라벨만 사용했습니다. CUDA Graph에서 `histc`와 Triton은 입력을 바꾼 뒤에도 정확히 재실행됐습니다. `bincount`는 CPU와 GPU 사이의 복사에서 캡처에 실패했습니다.

위 표는 RTX 3080의 측정 결과입니다. 히스토그램, grouped GEMM, MoE의 [RTX 4090 실측 결과](results/rtx4090/README.md)도 확인할 수 있습니다. Ampere, Ada, Hopper, Blackwell의 5개 타깃에 대해서는 오프라인 컴파일을 확인했습니다. [전체 실측 CSV](results/rtx3080/histogram.csv) · [컴파일 결과](results/offline/histogram/compile-targets.csv)

## 그룹 행렬곱

[RTX 3080 스케줄·맵 재사용 실험](results/rtx3080/grouped-gemm-schedule/README.md)에서 같은 타일로 직접 탐색과 타일 맵을 비교했습니다. 맵 생성 및 선택 비용을 포함한 다중 GEMM 측정에서는 재사용이 가능한 일부 일반 실행에서만 이득이 재현됐습니다.

한 텐서에 모아 둔 입력 행을 그룹마다 다른 가중치 행렬과 곱합니다. 호출마다 그룹별 입력 행 수를 바꿀 수 있습니다. Triton 구현은 그룹 경계를 GPU에서 읽습니다. RTX 3080에서 PyTorch 2.14.1+cu126의 기본 FP16 그룹 행렬곱은 경계를 CPU로 복사하고 그룹별로 커널을 실행했습니다. CUDA Graph 캡처도 그 복사에서 실패했습니다.

GPU 경계 직접 탐색, GPU 타일 맵 생성, 고정 CTA 스케줄링을 비교했습니다. 세 구현은 같은 행렬곱 타일 코드를 사용합니다. 고정 CTA 스케줄링은 [Triton 공식 예제](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html)를 참고해 다른 구현과 동일한 입력 텐서와 GPU 경계를 받도록 맞췄습니다.

| FP16 입력 | 출력 타일 | 고정 CTA | 직접 탐색 | GPU 타일 맵 |
|---|---|---:|---:|---:|
| 8개 그룹, 64행, 균등, K=128, N=128 | 16×32 | 12.04 µs | 13.68 µs | 13.03 µs |
| 8개 그룹, 4,096행, 균등, K=1,024, N=1,408 | 64×128 | 229.50 µs | 210.58 µs | 213.57 µs |
| 8개 그룹, 4,096행, 편향, K=1,024, N=1,408 | 64×128 | 261.24 µs | 241.09 µs | 233.84 µs |

표는 CUDA Graph 재실행을 묶어서 CUDA 이벤트로 측정한 시간의 중앙값입니다. GPU에서 그룹 경계를 변경한 뒤 세 구현 모두 기준 결과와 일치했습니다. 일반 호출 8개 조건에서 직접 탐색과 고정 CTA의 PyTorch 피크 할당량은 같았고, GPU 타일 맵은 1,024바이트를 추가 사용했습니다. 가장 빠른 구현은 입력 크기와 타일 크기에 따라 달라졌습니다. RTX 3080 한 대에서 합성 데이터의 순방향 연산을 측정했습니다.

저장소 루트에서 위 가상 환경으로 실행합니다.

```bash
.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_mm_probe
.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_test
.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_reference_check
mkdir -p results/local
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench)
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_graph_bench)
```

[설계 및 참고 논문](docs/grouped/plan.md) · [일반 호출 시간과 피크 메모리](results/rtx3080/grouped-gemm.csv) · [동일 타일 CUDA Graph 결과](results/rtx3080/grouped-gemm-graph.csv)

### 토큰 읽기와 그룹 행렬곱 융합

직접 탐색 경로에 CUDA 토큰 번호를 넘기면 행렬곱 커널이 입력 행을 직접 읽습니다. 토큰이 여러 전문가에 배정된 경우에도 배정마다 출력 행을 하나씩 만듭니다. 비교 기준은 같은 입력 행을 `index_select`로 먼저 모은 뒤 동일한 그룹 행렬곱을 호출하는 방식입니다. 측정 범위는 이미 계산된 라우팅 정보부터 배정별 순방향 출력까지입니다.

RTX 3080에서 32개 전문가에 편향된 16,384개 배정의 토큰 순서를 섞은 경우, **971.25 µs에서 875.18 µs**로 줄었습니다. 기존 입력을 제외한 PyTorch 피크 할당량은 **76 MiB에서 44 MiB**로 줄었습니다. 생략한 입력 버퍼는 16,384 × 1,024개의 FP16 원소였습니다. CUDA Graph에서 토큰 번호와 그룹 경계를 함께 바꾼 뒤에도 기준 결과와 일치했습니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_gather_bench)
```

[토큰 읽기 융합 비교 CSV](results/rtx3080/grouped-gemm-gather.csv)

### 라우팅된 SwiGLU 전문가 순방향 계산

[MoE 구현](src/torch_gpu_optimization/moe/moe_forward.py)은 GPU의 top-k 전문가 번호와 가중치를 받습니다. 배정을 정렬하고 라우팅 메타데이터를 GPU 커널 하나에서 만듭니다. 첫 번째 행렬곱에서 토큰을 읽고, SwiGLU와 두 번째 행렬곱을 실행한 뒤, 전문가 출력을 가중 합산합니다. 합산에는 FP32를 사용합니다. 두 번째 행렬곱의 직접 탐색과 타일 맵 방식은 선택할 수 있습니다.

1,024토큰, 전문가 8개, 편향된 top-4 조건에서 라우팅 준비를 포함한 시간이 분리 연산 **584.95 µs**에서 64×128 타일 융합 경로 **429.40 µs**로 줄었습니다. 기존 입력을 제외한 PyTorch 피크 할당량은 약 **32 MiB에서 24 MiB**로 줄었습니다. 비교 기준은 같은 그룹 행렬곱 커널에 PyTorch의 라우팅 준비, 토큰 읽기, 활성화, 출력 병합을 붙인 구현입니다. RTX 3080 한 대에서 이미 계산된 top-k 번호와 가중치부터 측정했습니다. 라우터 점수 계산과 vLLM 실행은 측정 범위 밖입니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench)
```

[MoE 순방향 비교 CSV](results/rtx3080/moe-forward.csv)

#### 첫 번째 전문가 행렬곱에 SwiGLU 융합

`fused_swiglu=True`를 설정하면 첫 번째 행렬곱 커널이 게이트와 업 프로젝션 타일을 계산하고 SwiGLU를 적용한 결과만 기록합니다. 활성화 전 전체 행렬을 저장하는 버퍼를 없앱니다. 커널이 FP32 누산기 두 개를 함께 쓰므로, 타일 크기와 성능은 대상 GPU에서 확인해야 합니다.

RTX 3080에서 동일한 64×128 타일로 비교한 16개 조건 모두에서 별도 SwiGLU 커널보다 **1.02~1.54배** 빨랐습니다. 라우팅 준비를 포함한 1,024토큰·top-4 편향 사례는 **409.43 µs에서 381.26 µs**로 줄었고, 기존 입력을 제외한 피크 할당량은 약 **24 MiB에서 12 MiB**로 줄었습니다. 기존 경로가 기본값이고 융합 경로는 옵션으로 선택할 수 있습니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench --epilogue)
```

[동일 타일 융합 비교 결과](results/rtx3080/moe-forward-epilogue.csv)

### RTX 3080에서 vLLM과 비교

[비교 스크립트](src/torch_gpu_optimization/moe/benchmarks/moe_vllm_bench.py)는 동일한 FP16 입력, 가중치, GPU top-k 배정으로 vLLM 0.34.0의 비양자화 Triton `fused_experts`와 이 프로젝트의 SwiGLU 융합 경로를 실행합니다. 두 구현의 출력을 분리 연산 기준값과 비교했습니다. 환경은 Python 3.12, PyTorch 2.14.0+cu132, Triton 3.8.0으로 통일했습니다. vLLM은 테스트한 행렬 크기에 해당하는 RTX 3080 전용 튜닝 파일이 없어 기본 설정을 사용했습니다.

| 토큰 및 라우팅 | vLLM 전체 시간 | 프로젝트 전체 시간 | vLLM Graph | 프로젝트 Graph | 입력 외 피크 할당량, vLLM / 프로젝트 |
|---|---:|---:|---:|---:|---:|
| 256, 균등 | 359 µs | 371 µs | 47 µs | 72 µs | 1.63 / 0.75 MiB |
| 1,024, 편향 | 449 µs | 382 µs | 516 µs | 360 µs | 25.02 / 12.03 MiB |
| 2,048, 균등 | 1,510 µs | 1,910 µs | 1,648 µs | 1,799 µs | 75.05 / 36.06 MiB |

세 번 실행한 결과의 중앙값입니다. 전체 시간에는 라우팅 준비와 호스트 호출이 포함되며, Graph 시간은 재실행 중 CUDA 이벤트로 측정했습니다. 8개 조건 모두에서 프로젝트의 PyTorch 피크 할당량이 낮았고, 속도 순위는 입력 크기와 측정 방식에 따라 달랐습니다. 테스트는 미리 계산된 top-k 배정에서 전문가 순방향 출력까지입니다.

vLLM 0.34.0을 설치한 별도 Python 3.12 환경에서 결과를 저장할 디렉터리로 이동한 뒤 `python -m torch_gpu_optimization.moe.benchmarks.moe_vllm_bench`를 실행합니다. [3회 측정 CSV](results/rtx3080/moe-vllm.csv)

#### 두 행렬곱의 타일을 따로 튜닝

`moe_forward(..., config=..., down_config=...)`로 첫 번째 게이트·업 행렬곱과 두 번째 다운 행렬곱의 타일을 따로 지정할 수 있습니다. 2,048토큰 균등 분포에서 40개 조합을 CUDA Graph로 비교한 결과, 첫 번째는 128×64, 두 번째는 64×128이 가장 빨랐습니다. 두 타일의 K 크기는 32입니다.

선택한 설정을 고정한 뒤 조건별로 새 입력 세 개를 사용했고, 튜닝에 쓰지 않은 1,792토큰과 2,304토큰도 검증했습니다. 2,048토큰 균등 입력의 전체 시간은 기본 타일 **1,245 µs**, 선택 타일 **1,254 µs**였습니다. 2,304토큰 균등 입력에서는 각각 **1,592 µs**, **1,733 µs**였습니다. 기본 타일을 유지하며, 시간은 같은 검증 세션 안에서 비교합니다.

```bash
# vLLM 0.34.0을 설치한 별도 환경에서 실행합니다.
python -m torch_gpu_optimization.moe.benchmarks.moe_tile_tune
```

[타일 탐색 결과](results/rtx3080/moe-tile-sweep.csv) · [별도 입력 검증 결과](results/rtx3080/moe-tile-validation.csv)

#### 출력 병합의 GPU 메모리 절감

`fused_combine=True`를 쓰면 두 번째 행렬곱에서 라우팅 가중치를 곱하고 토큰별 FP32 버퍼에 바로 더합니다. 배정마다 전체 출력 행렬을 따로 저장하는 버퍼가 사라집니다. FP32 원자적 덧셈은 합산 순서가 바뀔 수 있으므로, PyTorch 결정적 실행 모드에서는 고정 순서 합산으로 돌아갑니다. 기본 경로도 고정 순서 합산입니다.

1,024토큰, 은닉 크기 1,024, 중간 크기 256, top-8 균등 입력에서 기존 입력을 제외한 피크 할당량은 **20.06 MiB에서 8.13 MiB**로 줄었습니다. 전체 시간 중앙값은 **459 µs에서 471 µs**로 늘었습니다. 속도는 입력에 따라 달랐고 가장 작은 사례에서는 기존 경로의 메모리 사용량이 더 적었습니다. 독립 FP16·BF16 기준 비교, 라우팅 변경 후 CUDA Graph 재실행, 결정적 실행 경로 검사를 통과했습니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_combine_bench)
```

[출력 병합 3회 실측 결과](results/rtx3080/moe-combine.csv)

### 소규모 배치의 단일 커널 라우팅

`route_kernel_sort=True`를 설정하면 배정이 512개 이하일 때 전문가 기준 안정 정렬, 전문가별 그룹 경계, 배정 순서와 역순서 계산을 Triton 커널 하나로 처리합니다. 더 큰 입력은 기존 CUDA 정렬로 돌아갑니다. 중복 전문가 번호가 있어도 기존 메타데이터와 순서까지 일치합니다.

RTX 3080의 128토큰·top-4 균등 입력에서 라우팅 준비 시간은 **147 → 67 µs**, 전문가 순방향 전체 시간은 **375 → 277 µs**였습니다. 순방향 CUDA Graph 재실행도 **84.66 → 60.95 µs**로 줄었습니다. 같은 SwiGLU 전문가 구현으로 세 번 비교한 중앙값이며, 새 경로는 옵션으로 제공합니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_route_bench)
```

[소규모 배치 라우팅 결과](results/rtx3080/moe-route.csv)

### 라우터의 top-k 선택과 정규화 융합

`fused_topk_softmax`는 전문가 선택과 선택한 로짓의 소프트맥스를 한 커널로 처리합니다. 유한한 FP16·BF16·FP32 CUDA 로짓을 받고, 가중치는 FP32로 반환합니다. 동점은 전문가 번호 오름차순으로 처리합니다. `moe_forward_from_logits`는 이 라우터를 기존 전문가 경로에 연결합니다.

RTX 3080의 32토큰·전문가 32개·top-2 조건에서 라우터 CUDA Graph 재실행의 호출당 GPU 시간은 PyTorch `topk`와 소프트맥스 **11.28 µs**, 융합 구현 **1.45 µs**였습니다. 일반 호출 시간은 각각 **63.49 µs**, **65.49 µs**였습니다. 같은 전문가 순방향 경로의 Graph GPU 시간은 **63.55 µs에서 51.34 µs**로 줄었습니다. 그래프 하나에 16회 호출을 묶어 측정한 세 번의 중앙값입니다. 로짓이 주어진 시점부터 재며, 로짓을 만드는 행렬곱은 포함하지 않습니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_router_bench)
```

[라우터 벤치마크](results/rtx3080/moe-router.csv)

### 라우터 행렬곱과 top-k 융합

`fused_linear_topk`는 FP16이나 BF16 입력으로 최대 128개 전문가의 점수를 계산하고 바로 top-k 선택과 정규화를 합니다. 선택된 전문가 번호와 확률만 기록해 전체 점수 행렬의 임시 버퍼를 없앱니다. `moe_forward_from_projection`으로 기존 전문가 경로에 연결할 수 있습니다.

RTX 3080의 32토큰·32전문가 조건에서, PyTorch 행렬곱 뒤 Triton top-k를 호출하는 기존 경로 대비 라우터 전체 시간이 **111.46 → 68.92 µs**, 전문가 순방향까지 포함한 시간은 **405.88 → 350.46 µs**로 줄었습니다. 256토큰·128전문가에서는 라우터 CUDA Graph 시간이 **5.43 → 7.90 µs**로 늘었고, 전체 순방향 시간은 거의 같았습니다. 소규모 배치에서 선택할 수 있는 경로로 제공합니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_linear_router_bench)
```

[라우터 행렬곱 및 top-k 비교](results/rtx3080/moe-linear-router.csv)

### MoE 가중치 INT8 양자화

`quantize_expert_weights`는 가중치를 대칭 INT8과 전문가의 출력 열별 FP32 스케일로 저장합니다. 직접 탐색 경로는 INT8 값을 읽어 행렬곱 타일 안에서 입력의 부동소수점 타입으로 변환하고, FP32 누산값에 스케일을 곱합니다. 전체 역양자화 가중치 텐서를 따로 만들 필요가 없습니다. 활성값은 FP16 또는 BF16을 유지하고, 가중치 변환 비용은 추론 시간 측정에 포함하지 않았습니다.

RTX 3080의 32전문가·1,024토큰 사례에서 스케일을 포함한 전문가 상주 가중치는 **216 → 108.47 MiB**로 줄었고, 순방향 시간 중앙값은 **895.94 → 919.70 µs**였습니다. 64토큰 CUDA Graph에서는 **220.03 → 164.27 µs**였고, 일반 호출 시간은 비슷했습니다. 합성 입력 4개에서 FP16 기준 출력 대비 상대 L2 오차는 **1.23~1.37%**였습니다. 이 수치는 전문가 출력 오차이며, 모델 전체 평가나 torchao·vLLM INT8 커널과의 비교는 포함하지 않습니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_quantization_bench)
```

[가중치 메모리·실행 시간·출력 오차](results/rtx3080/moe-int8.csv)

#### vLLM INT8 동일 조건 비교

[비교 스크립트](src/torch_gpu_optimization/moe/benchmarks/moe_int8_vllm_bench.py)는 vLLM 0.34.0의 Triton W8A16 경로와 이 프로젝트에 같은 INT8 가중치, 출력 열별 FP32 스케일, FP16 활성값과 top-k 배정을 넣습니다. 두 구현 모두 같은 Python 3.12·PyTorch 2.14.0+cu132 환경에서 실행했습니다. 해당 RTX 3080 전용 튜닝 파일이 없어 vLLM은 기본 설정을 사용했습니다.

| 입력 | 일반 실행 vLLM / 프로젝트 | CUDA Graph GPU 시간 vLLM / 프로젝트 | 피크 임시 할당량 vLLM / 프로젝트 |
|---|---:|---:|---:|
| 64토큰, 균등 | 438 / 366 µs | 101 / 162 µs | 0.82 / 0.38 MiB |
| 1,024토큰, 균등 | 768 / 684 µs | 714 / 639 µs | 37.53 / 18.03 MiB |
| 1,024토큰, 편향 | 1,123 / 891 µs | 1,096 / 870 µs | 38.53 / 19.03 MiB |

세 번 실행한 중앙값입니다. 양쪽 INT8 출력의 상대 L2 차이는 최대 **0.042%**였습니다. INT8 가중치 저장량은 두 구현이 같고, 표의 메모리는 순방향 호출 중 추가로 할당한 용량입니다. 프로젝트의 임시 할당량은 8개 조건 모두에서 더 적었고, 256토큰 이하의 CUDA Graph 6개 조건에서는 vLLM이 더 빨랐습니다.

[FP16·INT8 동일 조건 비교 결과](results/rtx3080/moe-int8-vllm.csv)

#### RTX 3080 소규모 배치 INT8 타일 튜닝

[INT8 튜닝 스크립트](src/torch_gpu_optimization/moe/benchmarks/moe_int8_tile_tune.py)는 64토큰·32전문가의 균등 및 편향 라우팅에서 두 행렬곱 모두 16×128×64 타일을 선택했습니다. 설정을 고정한 뒤, 튜닝에 사용하지 않은 32·96·256토큰을 포함해 조건마다 새 샘플 3개로 검증했습니다. 전문가 차원은 H=512, F=1,024이고, vLLM은 같은 환경과 가중치에서 기본 W8A16 설정을 사용했습니다.

```python
tile = dict(BLOCK_M=16, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=2, GROUP_M=1)
# moe_forward 호출에 weight_scales, config=tile, down_config=tile을 넘깁니다.
```

64토큰 균등 입력의 CUDA Graph 시간은 프로젝트 기본 타일 **166.66 µs**, 선택한 타일 **91.52 µs**, vLLM **102.18 µs**였습니다. 튜닝에 쓰지 않은 256토큰 편향 입력은 각각 **245.69, 157.88, 225.28 µs**였습니다. 프로젝트의 피크 임시 할당량은 타일 변경 전후가 같았습니다. 검증 범위는 RTX 3080과 위 전문가 크기이며, 기존 기본값은 유지했습니다.

[타일 탐색 결과](results/rtx3080/moe-int8-tile-sweep.csv) · [별도 입력 검증 자료](results/rtx3080/moe-int8-tile-validation.csv)

### 실험용 그룹별 INT4 가중치

`pack_int4_expert_weights`는 대칭 INT4 값 두 개를 한 바이트에 저장하고 입력 채널 32·64·128개 그룹마다 FP32 스케일을 둡니다. 직접 행렬곱 커널은 필요한 타일만 읽어서 값을 풀고 스케일을 적용합니다. K 타일은 그룹 크기를 나누는 짝수여야 합니다. 64채널 형식은 두 스케일 텐서를 `weight_scales`로 넘기고 `int4_group=64`를 지정합니다.

| 32전문가·1,024토큰 | FP16 | INT8 | INT4 (64채널 그룹) |
|---|---:|---:|---:|
| 전문가 가중치 저장량 | 216.00 MiB | 108.47 MiB | 60.75 MiB |
| 전체 실행 시간 | 915 µs | 917 µs | 1,920 µs |
| FP16 출력 대비 상대 L2 오차 | 0% | 1.37% | 18.94% |

RTX 3080에서 세 번 실행한 중앙값입니다. INT4는 가중치 저장량을 줄였지만, 테스트한 큰 입력에서 값 복원과 스케일 적용 비용으로 지연 시간이 늘었습니다. 출력 오차는 합성 전문가 입력으로 측정했습니다. 실험용 옵션이며 기존 FP16 및 INT8 경로를 계속 사용할 수 있습니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_int4_bench)
```

[FP16·INT8·INT4 측정 결과](results/rtx3080/moe-int4.csv)

### 3080과 4090에서 같은 INT8 벤치마크 실행

두 장비에서 동일한 커밋과 Python 환경을 사용합니다. 입력과 가중치를 CPU에서 같은 시드로 만들고, 타일을 고정한 채 조건마다 세 번 측정합니다. 실행 커밋·GPU·드라이버·라이브러리 버전과 데이터 해시가 결과에 함께 기록됩니다. 소프트웨어 버전과 데이터 해시가 맞는 실행끼리 비교하고 GPU별 결과 디렉터리는 분리합니다.

```bash
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --out results/local/cross-gpu
```

기본 실행은 vLLM 설치 없이 프로젝트 커널끼리 비교합니다. 두 장비에서 동일한 vLLM 환경을 쓸 수 있으면 `--with-vllm`으로 기본 W8A16 경로를 추가합니다. 일반 실행 시간과 CUDA Graph 시간은 각각 비교합니다.

[RTX 3080 기준 결과](results/rtx3080/cross-gpu/)와 [RTX 4090 비교 결과](results/rtx4090/cross-gpu/README.md)는 같은 커밋 `5829980`과 동일한 데이터 해시로 측정했습니다. 두 GPU 모두 CUDA Graph에서 32·64·256토큰은 16행 타일이, 1,024토큰은 32행 타일이 가장 빨랐습니다.

#### 작업 공간을 제한한 고정 순서 출력 병합

`combine_chunk_cols`는 두 번째 행렬곱의 출력 열을 조각으로 나누고 배정 버퍼를 재사용합니다. 각 조각에서 토큰별 배정 순서대로 합산하며 원자적 덧셈은 사용하지 않습니다. 직접 스케줄러의 FP16·BF16·INT8·INT4와 함께 사용할 수 있고, PyTorch 결정적 실행 모드에서도 작동합니다.

| 1,024토큰·top-8 균등 | 전체 시간 | CUDA Graph GPU 시간 | 피크 임시 할당량 |
|---|---:|---:|---:|
| 기존 고정 순서 | 465 µs | 363 µs | 20.06 MiB |
| FP32 원자적 합산 | 502 µs | 377 µs | 8.13 MiB |
| 고정 순서, 128열씩 | 1,429 µs | 417 µs | 8.06 MiB |
| 고정 순서, 256열씩 | 883 µs | 371 µs | 10.06 MiB |

RTX 3080에서 세 번 실행한 중앙값입니다. 조각을 작게 하면 임시 메모리는 줄고 커널 호출 횟수는 늘어납니다. 기본값은 기존 고정 순서 합산이며, 필요할 때 열 분할을 선택할 수 있습니다.

```bash
(cd results/local && ../../.venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_chunked_combine_bench)
```

[RTX 3080 3회 측정 결과](results/rtx3080/moe-chunked-combine.csv) · [RTX 4090 시간·임시 메모리 비교](results/rtx4090/chunked-combine/README.md)

#### INT8 타일 자동 선택 옵션

`auto_int8_tiles=True`는 RTX 3080·4090에서 FP16 활성값과 INT8 가중치를 쓰는 직접 SwiGLU 경로의 특정 크기(32전문가, H=512, F=1,024, top-2 또는 top-4)에 적용됩니다. 32~256토큰은 16행 타일, 257~1,024토큰은 32행 타일을 사용합니다. 범위를 벗어나거나, 타일을 직접 지정했거나, 원자적 병합 또는 열 분할 병합을 쓸 때는 자동 선택을 적용하지 않습니다.

RTX 3080에서 자동 선택이 적용된 별도 검증 10개 조건 모두 CUDA Graph 시간이 기본 타일보다 짧았습니다. 128토큰 균등 사례에서 CUDA Graph는 **186.83 → 104.01 µs**였지만, 일반 실행은 **303.28 → 311.33 µs**로 늘었습니다. 1,536토큰에서는 기존 기본값을 사용했습니다. 일반 실행 결과가 입력에 따라 달라 자동 선택은 옵션으로 제공합니다. RTX 4090에서도 자동 선택이 적용된 검증 조건 10개 모두 CUDA Graph 시간이 줄었습니다. 128토큰 균등 사례의 CUDA Graph는 **73.28 → 37.85 µs**, 일반 실행은 **96.86 → 100.58 µs**였습니다. 타일을 직접 비교했을 때는 257·384·512토큰에서 16행 타일이 더 빨랐습니다. [RTX 4090 검증 및 경계 측정](results/rtx4090/tile-policy/README.md)

```bash
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite transition --out results/local/tile-transition
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite held-out --out results/local/tile-held-out
```

[RTX 3080 전환 구간 측정](results/rtx3080/tile-policy/transition/) · [별도 입력 검증](results/rtx3080/tile-policy/held-out/)

[3080·4090 동일 조건 전환 구간 비교](results/rtx3080/tile-policy/crossover/README.md)에서 두 GPU 모두 576·640토큰의 CUDA Graph 타일 순위가 라우팅 분포에 따라 달랐습니다. 자동 선택 규칙은 그대로 유지했습니다.

### 실제 Granite MoE 체크포인트 검증

공개 [Granite 3.0 1B A400M Instruct](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct)의 라우터, 어텐션, 생성 코드를 그대로 사용하고 전문가 연산만 교체합니다. 원본 모델의 전문가 경로와 이 프로젝트의 FP16 고정 순서·열 분할·원자적 합산, W8A16, 네이티브 W8A8을 비교합니다. 모델과 [WikiText 테스트 데이터](https://huggingface.co/datasets/Salesforce/wikitext)의 리비전은 `granite_prepare.py`에 고정했습니다.

두 GPU에서 Python 3.10, PyTorch 2.14.1+cu126, Triton 3.8.0을 사용합니다. 아래처럼 기존 벤치마크 환경을 유지하면서 추가 라이브러리를 별도 디렉터리에 설치할 수 있습니다. 모델은 한 번만 내려받아 모든 경로에서 재사용합니다.

```bash
mkdir -p results/local
.venv/bin/python -m pip install --target results/local/granite-deps \
  'transformers==5.20.0' 'tokenizers==0.23.3' 'huggingface-hub==2.5.0' \
  'pyarrow==25.0.0' 'safetensors==0.8.0'
export PYTHONPATH="$PWD/results/local/granite-deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
HF_HUB_DISABLE_XET=1 .venv/bin/python -m torch_gpu_optimization.granite.granite_prepare results/local/granite-input
bash scripts/granite/validate_moe.sh results/local/granite-input results/local/granite-validation
```

모드는 서로 다른 프로세스에서 실행합니다. 기본값으로 WikiText 8,192토큰의 perplexity를 측정합니다. 속도 측정은 128·512토큰 프리필과 128토큰 프롬프트에서 12토큰을 생성하는 전체 시간입니다. 메모리 수치는 프로세스의 PyTorch CUDA 할당량이며, 생성 비교는 프롬프트 한 건을 대상으로 합니다.

[RTX 3080 실제 모델 결과](results/rtx3080/granite-moe/README.md)에 여섯 경로를 모두 기록했습니다. 열 분할 FP16은 고정 순서 경로와 8,192개 토큰 선택이 모두 일치했고, 실행 시간 대신 임시 메모리를 줄였습니다. W8A16은 모델 상주 메모리를 1,146 MiB 줄였습니다. 네이티브 W8A8은 이번 실행에서 W8A16보다 느리고 perplexity가 높아 선택 옵션으로 둡니다.

[RTX 4090 실모델 결과](results/rtx4090/granite-moe/README.md)는 같은 체크포인트와 8,192토큰 평가를 재현했습니다. 초기 512토큰 프리필에서는 W8A8이 빨랐지만, [후속 반복 실험](results/rtx4090/granite-decode/README.md)에서 첫 토큰 지연 개선은 일관되게 재현되지 않았습니다. 실측한 워크로드에서 디코드는 더 느렸고 perplexity는 높았습니다.

### 단일 토큰 W8A16 디코드

`moe_forward`에서 `single_token_gemv=True`를 지정하면 INT8 가중치, 출력 채널별 스케일, 융합 SwiGLU, 고정 순서 병합을 사용하는 단일 토큰 입력에 GEMV를 적용합니다. 여러 토큰 입력과 다른 구성은 기존 grouped 경로를 사용합니다. 기본값은 꺼짐입니다. 두 투영 중 하나라도 K가 4,096을 넘으면 reduction GEMV는 기존 grouped 경로를 사용합니다. `single_token_gemv="ordered"`는 grouped GEMM의 누산 순서를 유지하면서 할당을 직접 처리합니다. 벤치마크는 입력 파일 해시와 런타임 버전을 기록합니다.

위 절차로 Granite 입력을 준비한 뒤 `python -m torch_gpu_optimization.granite.checks.granite_decode_gemv_test`를 실행하고, `python -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench`에 `--gemv --greedy`를 추가하면 캐시를 사용한 디코드 지연, 동일 후속 토큰에서의 로짓 오차, 자유 생성 토큰을 비교할 수 있습니다. [RTX 4090 실험](results/rtx4090/granite-gemv/README.md)

[RTX 3080 공용 경로 검증](results/rtx3080/granite-gemv/README.md)에서 디코드 지연이 8.1–9.2% 줄었고, 12토큰 자유 생성은 프롬프트 12개 모두 일치했고, 128토큰 생성은 12개 중 11개가 완전히 일치했습니다.

[RTX 4090 런타임 후속 검증](results/rtx4090/granite-gemv/runtime128/README.md)에서 캐시 디코드 지연이 14.8–15.5% 줄었습니다. 프롬프트마다 128토큰을 자유 생성했을 때 12개 중 10개 응답이 기존 grouped W8A16과 끝까지 일치했습니다.

[RTX 3080 ordered GEMV 검증](results/rtx3080/granite-gemv/ordered/README.md)에서 디코드 지연이 8.1–9.5% 줄었고 128토큰 자유 생성은 프롬프트 12개 모두 일치했습니다.

[RTX 3080 장기 디코드 검증](results/rtx3080/granite-gemv/ordered/long-decode/README.md)에서 독립 프로세스 3개로 측정한 64·128스텝 디코드 지연은 기존 grouped 경로보다 9.9–11.5% 낮았습니다.

[RTX 3080 Granite 프리필 타일 실험](results/rtx3080/granite-moe/prefill-tiles/README.md)에서 고정 타일이 일부 프롬프트를 개선했습니다. 새 프롬프트에서 자동 선택 경로의 개선은 재현되지 않아 Granite 크기에는 기존 기본 타일을 유지합니다.

[작은 배치 Linear + GELU 검증](results/rtx3080/linear-gelu/README.md)에서는 Triton 융합과 PyTorch eager·고정 shape autotune을 비교했습니다. FP16 한 조건에서 CUDA Graph 지연 개선이 반복됐고, 프로파일링한 조건에서는 컴파일러도 Triton과 동일하게 커널 하나와 출력 버퍼 하나를 사용했습니다.

[RTX 3080 MoE 가중치 양자화와 torchao 비교](results/rtx3080/granite-moe/torchao/README.md)에서 같은 Granite 가중치와 라우팅으로 grouped 경로와 전문가별 경로를 비교했습니다. 전체 모델의 packed INT4는 상주 할당량을 890–962 MiB로 줄였고, W8A16 대비 512토큰 프리필 지연과 WikiText perplexity가 높았습니다.

[Granite 전문가 투영별 INT8·INT4 혼합](results/rtx3080/granite-moe/mixed-weights/README.md)에서 gate/up을 INT4 그룹 64로 저장하면 전체 INT8 대비 상주 메모리가 339 MiB 줄었습니다. WikiText 두 구간에서 프리필 지연과 품질 변화도 확인했습니다.

[RTX 3080 vLLM MoE 출력 병합 비교](results/rtx3080/vllm-combine/README.md)에서 동일한 down projection 및 합산 범위를 재현하고, 열 분할 폭별 지연과 피크 메모리를 측정했습니다.

## 희소 행렬 실험

[RTX 4090 Split-K·희소 어텐션 후속 검증](results/rtx4090/splitk-attention-followup/README.ko.md)에서 CUTLASS와 Triton을 비교하고 BF16 직접 출력과 QK 타일을 측정했습니다.

- [RTX 3080 FP32 CSR SpMM](results/rtx3080/sparse-spmm/README.ko.md)에서 행별 처리와 긴 행 분할을 PyTorch CUDA CSR과 비교했습니다.
- [RTX 3080 FP32 SDDMM](results/rtx3080/sparse-sddmm/README.ko.md)에서 샘플 내적 융합, CSR 오프셋 직접 사용, 타일별 인덱스 방식의 속도와 메모리를 비교했습니다.
- [RTX 4090 SDDMM·SpMM 후속 검증](results/rtx4090/sddmm-pitch-followup/README.ko.md)에서 피치 직접 출력, INT8 양자화, 비트맵 계획, 좁은 타일을 실측했습니다.
- [RTX 4090 CSR 어텐션 후속 검증](results/rtx4090/csr-attention-followup/README.ko.md)에서 행 스케줄, CTA 재배치와 packed QKV를 실측했습니다.

[RTX 4090 선형·희소 연산 검증](results/rtx4090/runtime-coverage/)에서는 bias를 포함한 MLP, Split-K, dense INT8, residual RMSNorm, CSR SpMM, SDDMM, 희소 어텐션을 실측했습니다.

## GEMM·GEMV 실험

[RTX 3080 GEMM·GEMV 한국어 결과](results/rtx3080/linear-splitk/README.ko.md)에서 타일 크기, 행 간격, MLP 융합, Split-K 작업공간과 분할 스케줄 비교를 볼 수 있습니다.

[고정 순서 FP32 Linear](results/rtx3080/linear-ieee/README.ko.md)에서 저정밀 가중치를 레지스터에서 FP32로 변환하는 경로의 속도와 메모리를 비교했습니다.

[RTX 4090 IEEE Linear·희소 연산 후속 검증](results/rtx4090/ieee-sparse-followup/README.ko.md)에서 packed weight, hybrid SDDMM, SpMM을 실측했습니다.
