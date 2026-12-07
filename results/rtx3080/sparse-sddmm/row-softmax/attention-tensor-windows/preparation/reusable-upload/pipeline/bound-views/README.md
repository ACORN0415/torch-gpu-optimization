# Reuse CUDA plan views between uploads

[한국어](README.ko.md)

Bind the pinned CPU snapshot to a reusable GPU buffer once, then update the existing plan with each upload.

```python
snapshot = cpu_plan.prepare_upload(pin_memory=True)
buffer = torch.empty_like(snapshot.storage, device="cuda")
bound = snapshot.bind(buffer)
device_plan = bound.upload(non_blocking=True)
```

The plan aliases the destination buffer and refers to the new contents after each upload. Finish prior consumers before overwriting the buffer. When using separate streams, use events to order the upload and its consumers, as in the [benchmark](../bench.py).

The RTX 3080 test reuses the same two GPU buffers and compares constructing plan views on every upload with binding them once. It runs both approaches with serial scheduling and a separate copy stream, using nine shuffled rounds per phase and three independent processes. All variants passed bitwise comparison against independent GPU plans with alternate uploads and changed Q inputs.

| Alternating pair | Serial reduction, 64 calls | Overlap reduction, 64 calls | Overlap fraction before → after |
|---|---:|---:|---:|
| bcsstk16 / bcsstk18 | 0.05% | 21.86% | 43.35% → 54.42% |
| cage12 / bcsstk17 | −0.47% | 0.02% | 11.28% → 9.59% |

Reductions are medians of paired timing reductions. The bcsstk16/bcsstk18 overlapped path changed from a median of 14.63 to 11.43 ms. Nsight measured almost identical total GPU copy time before and after binding on both pairs. The measurements show a gain for the smaller alternating pair with overlap and little effect for the larger pair. The benchmark did not isolate the host dispatch time from GPU scheduling. Maximum extra GPU allocation was unchanged across the paired methods.

Measurements exclude initial host snapshot construction, GPU buffer allocation and view binding. The entire GPU run used the shared lock. Windows telemetry was not sampled continuously.

[Paired results](summary.csv) · [Nsight traces summary](nsys-overlap.csv)

Use the [pipeline reproduction procedure](../README.md) with `--compare-bound`. Use `--profile overlap` and `--profile bound-overlap` for the paired Nsight captures.
