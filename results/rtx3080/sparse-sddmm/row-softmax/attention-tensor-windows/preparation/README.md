# Compute reverse key indices only for accepted attention windows

The planner obtains sorted unique keys to decide whether a window fits. It now builds the per-edge reverse indices only after the window passes that check. Each accepted window uses binary search over its sorted keys. The same CPU inputs produce identical row assignments, metadata and buffers.

These are CPU plan creation medians in ms from five paired repetitions in one process on the RTX 3080 host. Both builders run once before measurement and alternate order within each fixture. The timer excludes data loading, plan comparison and GPU transfer. All cases use a 128-key limit and a minimum of 128 edges.

| Matrix | Fixed plan, old / new (ms) | Adaptive plan, old / new (ms) |
| --- | ---: | ---: |
| bcsstk17 | 29.56 / 20.60 | 32.86 / 23.75 |
| cage12 | 140.26 / 66.75 | 148.26 / 69.51 |
| Wiki-Vote | 5.86 / 3.03 | 6.29 / 3.17 |

Additional results for a minimum of 256 edges are in the [CPU log](cpu.log). Exact comparisons covered all six cases at both thresholds and empty and partial synthetic rows. The CUDA Graph replay check passed with all three adaptive key groups in the same plan. The optimization changes CPU preparation, and the resulting GPU kernel and logical payload are identical. [Replay log](replay.log)

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/preparation/benchmark.py
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/variable-key-tiles/check.py
```
