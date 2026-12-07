"""Calibrate on phases 1–3 and evaluate the cost planner on a separate phase."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from torch_gpu_optimization.sparse.attention.sparse_attention_execution_planner import (
    AttentionExecutionCost, select_attention_config,
)


MASKS = ("email-Eu-core", "bcsstk17", "cage12")


def load_phase(directory, mask, phase):
    with (directory / f"{mask}-{phase}.csv").open(newline="") as stream:
        timings = {}
        for row in csv.DictReader(stream):
            timings[int(row["calls"]), row["method"]] = (
                float(row["setup_us"]), float(row["batch_us"]), float(row["total_us"]),
            )
    with (directory / f"{mask}-{phase}-environment.json").open() as stream:
        resident = json.load(stream)["resident_setup"]
    return timings, resident


def candidates(training, *, already_resident, calls, first_call_model):
    result = []
    for method in sorted({method for _, method in training[0][0]}):
        setup = []
        per_call = []
        allocated = []
        first_calls = []
        for timings, residency in training:
            metadata = residency.get(method, {})
            initial_setup = 0 if already_resident else metadata.get("setup_us", 0)
            setup.extend(prep + initial_setup for (_, name), (prep, _, _) in timings.items() if name == method)
            per_call.extend(batch / count for (count, name), (_, batch, _) in timings.items()
                            if name == method and count >= 64)
            allocated.append(metadata.get("allocated_bytes", 0))
            if first_call_model:
                first_calls.append(timings[1, method][1])
        steady_us = median(per_call)
        call_us = ((median(first_calls) + (calls - 1) * steady_us) / calls
                   if first_calls else steady_us)
        result.append(AttentionExecutionCost(method, median(setup), call_us, max(allocated)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--heldout-phase", type=int, default=4)
    parser.add_argument("--first-call-model", action="store_true")
    args = parser.parse_args()
    if args.heldout_phase <= 3:
        parser.error("The held-out phase must be separate from calibration phases 1–3")
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("matrix", "scenario", "calls", "chosen", "estimated_us", "observed_us",
                         "fastest_feasible", "fastest_feasible_us", "regret_pct",
                         "faster_csr_us", "reduction_vs_faster_csr_pct"))
        for mask in MASKS:
            training = [load_phase(args.training, mask, phase) for phase in (1, 2, 3)]
            heldout, residency = load_phase(args.holdout, mask, args.heldout_phase)
            scenarios = (("first-batch", False, None), ("first-batch-512-kib", False, 512 * 1024),
                         ("already-resident", True, None))
            for scenario, already_resident, budget in scenarios:
                for calls in sorted({calls for calls, _ in heldout}):
                    profiles = candidates(training, already_resident=already_resident, calls=calls,
                                          first_call_model=args.first_call_model)
                    chosen = select_attention_config(profiles, expected_reuse=calls, max_resident_bytes=budget)
                    measured = {}
                    for profile in profiles:
                        if budget is not None and profile.resident_bytes > budget:
                            continue
                        setup = 0 if already_resident else residency.get(profile.name, {}).get("setup_us", 0)
                        measured[profile.name] = heldout[calls, profile.name][-1] + setup
                    fastest = min(measured, key=measured.__getitem__)
                    csr = min(time for name, time in measured.items()
                              if name in {"packed", "packed-online", "resident-packed", "resident-packed-online"})
                    actual = measured[chosen.name]
                    writer.writerow((mask, scenario, calls, chosen.name, round(chosen.total_us(calls), 3),
                                     round(actual, 3), fastest, round(measured[fastest], 3),
                                     round(100 * (actual / measured[fastest] - 1), 3), round(csr, 3),
                                     round(100 * (1 - actual / csr), 3)))


if __name__ == "__main__":
    main()
