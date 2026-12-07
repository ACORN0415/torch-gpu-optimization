# Graph-disjoint transfer of attention route calibration

[한국어](README.ko.md)

For each held-out matrix we chose the calibration graph with the closest fraction of CSR edges assigned to Tensor Core windows. The donor's measured preparation, per-call and resident-memory costs selected an execution path. Donors were email-Eu-core, bcsstk17 and cage12, using phases 1–3. No held-out graph timings were used to select candidates. We compared the transfer rule, a variant that disallows new persistent allocation at one call, and online CSR.

This is an offline post-plan evaluation. Window coverage is already available when the policy receives it. The benchmark charges the selected path's setup according to its residency scenario. It does not charge an extra hybrid plan just to discover coverage before choosing a CSR route. Therefore the results do not establish a pre-plan routing policy.

The held-out set includes bcsstk16, bcsstk18, ca-AstroPh and wiki-Vote on the same RTX 3080. Each mask ran in three independent processes across batch sizes 1, 16, 64, 256 and 1,024. As in the residency experiment, outputs matched the packed reference within FP32 tolerance. The oracle is the lowest measured total for each replicate. The table reports the median and maximum across the 20 conditions of the per-condition median loss relative to the oracle.

| Scenario | Policy | Median loss | Worst loss |
|---|---|---:|---:|
| First batch | Nearest coverage | 0.91% | 40.30% |
| First batch | No new residency at one call | 0.14% | 41.06% |
| First batch | Online CSR | 2.89% | 56.02% |
| Already resident | Nearest coverage | 0.00% | 53.10% |
| Already resident | Online CSR | 15.57% | 76.48% |

At 1,024 calls, bcsstk18 (86.62% coverage) used the bcsstk17 donor and selected cached hybrid, reducing first-batch time by 35.91% versus online CSR. bcsstk16 (30.69%) used cage12 as its donor and selected CSR, 40.30% behind the measured best first-batch path at the same count. Nsight confirmed a mixed 128-thread launch for both bcsstk masks at width 33 and value width 67. The profiling run used CUDA Graph and does not time the modeled eager dispatch. Coverage alone missed an important execution difference, so the policy stays in the offline evaluator.

Timing and profiling were serialized with the shared GPU lock. Windows telemetry was not collected continuously. This evaluates graph transfer on one hardware target and does not test transfer to another GPU.

[Transfer results](graph-transfer.csv) · [Nsight launch data](nsys-launch.csv) · [Fixture checksums](fixtures.sha256)

The structural matrices came from [NIST Matrix Market bcsstk16](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc2/bcsstk16.html) and [bcsstk18](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc2/bcsstk18.html). Uncompress each Matrix Market file and place that file inside a same-named tar.gz for the repository loader. Use the [residency benchmark](../../bench.py) with `--compare-plan-residency --calls 1 16 64 256 1024` and phases 7–9, then run `PYTHONPATH=src python <plan-residency>/evaluate_graph_transfer.py <plan-residency> <graph-holdout> graph-transfer.csv`.
