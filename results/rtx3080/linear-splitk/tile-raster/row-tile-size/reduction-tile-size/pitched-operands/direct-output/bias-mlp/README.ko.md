# bias·GELU·잔차를 포함한 선형 블록

[English](README.md)

단일 분할은 GEMM의 FP32 누산에, Split-K는 합산 결과에 bias를 한 번 더합니다. 이후 FP16·BF16으로 반올림하고 선택한 GELU를 적용합니다. 잔차는 GELU까지 반올림된 결과에 더합니다. K=0에서는 bias를 행마다 브로드캐스트하고 활성화와 잔차를 적용합니다.

FP16 비교는 bias를 적용한 확장 선형층, tanh GELU, bias를 적용한 축소 선형층, 원래 입력과의 잔차 합산으로 구성됩니다. PyTorch는 `addmm` 두 번, `aten.gelu.out`, 제자리 잔차 덧셈을 사용합니다. Triton은 패킹 입력과 가중치, 정렬 중간 버퍼를 사용합니다. 패킹 준비 시간은 Graph 타이밍에서 제외했고, PyTorch는 Triton 분할 수와 독립적으로 실행합니다.

세 시드에서 Graph 재생 50회 배치를 9라운드 교차 측정했습니다. FP64 GEMM과 각 FP16 반올림 경계를 재현한 참조값으로 변경 입력의 Graph 실행까지 검사했습니다. 최대 절대 오차는 양쪽 경로에서 65행 0.0078125, 129행 0.015625였습니다. 표의 단위는 µs입니다. Nsight는 65행을 사용하며, 단일 분할 융합 경로는 GEMM 두 개, 분할 4는 합산이 두 개 추가됩니다. 두 경로 모두 별도 활성화·잔차 커널이 없습니다. 소스 커밋은 `3f05d25`입니다. [작업공간 재사용 실험](workspace-reuse/README.ko.md)

## 측정 결과

| 행 수 | 모델 폭 | 은닉층 폭 | Triton 분할 수 | PyTorch | Triton |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65 | 513 | 2049 | 1 | 45.96 | 32.67 |
| 65 | 513 | 2049 | 4 | 45.94 | 25.74 |
| 129 | 1025 | 4097 | 1 | 186.45 | 95.46 |
| 129 | 1025 | 4097 | 4 | 174.41 | 88.31 |

## 재현 명령

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --seed "$seed" --out "seed-$seed.csv"
done
for spec in torch:1 fused:1 fused:4; do
  mode=${spec%:*}
  splits=${spec#*:}
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --profile "$mode" --profile-splits "$splits"
done
```
