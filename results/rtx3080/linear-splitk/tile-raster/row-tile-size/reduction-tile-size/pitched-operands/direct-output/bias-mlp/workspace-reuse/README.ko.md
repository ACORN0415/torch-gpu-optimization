# 호출자가 준비한 Split-K 작업공간 재사용

[English](README.md)

연속 FP32 작업공간 `(splits, M, N)`을 호출자가 전달할 수 있습니다. 입력·출력이나 epilogue 텐서와의 별칭, 맞지 않는 shape·장치·dtype·stride는 거부합니다. 첫 GEMM과 합산이 끝난 다음 두 번째 GEMM이 같은 버퍼를 쓰도록 단일 CUDA 스트림에서 실행합니다. 다른 스트림이라면 호출자가 실행 순서를 보장하고 Graph 재생이 끝날 때까지 버퍼를 유지해야 합니다.

각 선형층에 네 분할을 쓰고 기존 할당 방식과 사전 작업공간 재사용을 비교합니다. 50회 묶음을 인터리브한 Graph 및 동기화 벽시계 측정이며, eager는 Python 디스패치와 검증을 포함합니다. 세 시드를 별도 프로세스에서 실행했습니다. 표의 시간은 µs입니다. 호출 중 추가 할당 피크는 PyTorch 할당자 기준으로, 재사용 경로의 미리 할당한 상주 버퍼는 별도 열에 표시합니다. 장치 전체의 피크나 PyTorch 외부 할당을 나타내지 않습니다.

Nsight에서 두 경로는 GEMM 두 개와 합산 두 개를 실행했습니다. 재사용은 기존 Triton eager보다 빨랐지만 Graph 결과는 일관되지 않았고, 두 크기의 eager에서는 PyTorch가 더 빨랐습니다. 소스 커밋은 `f03a208`입니다.

## 측정 결과

| 행 수 | 방식 | CUDA Graph | Eager 배치 | 상주 작업공간 바이트 | Eager 추가 할당 피크 바이트 |
| --- | --- | ---: | ---: | ---: | ---: |
| 65 | PyTorch | 46.26 | 96.35 | 0 | 0 |
| 65 | 융합·호출 시 할당 | 25.95 | 237.48 | 0 | 2,131,456 |
| 65 | 융합·재사용 | 25.62 | 209.08 | 2,130,960 | 0 |
| 129 | PyTorch | 191.49 | 176.68 | 0 | 0 |
| 129 | 융합·호출 시 할당 | 90.58 | 221.38 | 0 | 8,456,704 |
| 129 | 융합·재사용 | 93.94 | 191.51 | 8,456,208 | 0 |

## 재현 명령

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --workspace-sweep --seed "$seed" --out "seed-$seed.csv"
done
for mode in fused reuse; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --profile "$mode" --profile-splits 4
done
```
