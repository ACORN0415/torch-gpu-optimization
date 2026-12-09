"""Transfer a calibration between graphs using Tensor Core edge coverage."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from evaluate_planner import MASKS, candidates, load_phase
from torch_gpu_optimization.sparse.attention.sparse_attention_execution_planner import select_attention_config


HOLDOUT_MASKS = ("bcsstk16", "bcsstk18", "wiki-Vote", "ca-AstroPh")


def coverage(directory, mask, phase):
    with (directory / f"{mask}-{phase}-environment.json").open() as stream:
        environment = json.load(stream)
    return environment["selected_edges"] / environment["edges"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    donor_coverage = {mask: coverage(args.training, mask, 1) for mask in MASKS}
    training = {mask: [load_phase(args.training, mask, phase) for phase in (1, 2, 3)] for mask in MASKS}
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("matrix", "coverage", "donor", "scenario", "calls", "policy", "chosen",
                         "median_observed_us", "median_oracle_gap_pct", "median_reduction_vs_csr_pct"))
        for mask in HOLDOUT_MASKS:
            edge_coverage = coverage(args.holdout, mask, 7)
            donor = min(donor_coverage, key=lambda name: abs(edge_coverage - donor_coverage[name]))
            trials = [load_phase(args.holdout, mask, phase) for phase in (7, 8, 9)]
            for calls in sorted({count for count, _ in trials[0][0]}):
                for already_resident in (False, True):
                    profiles = candidates(training[donor], already_resident=already_resident,
                                          calls=calls, first_call_model=False)
                    nearest = select_attention_config(profiles, expected_reuse=calls)
                    budget = 0 if calls == 1 and not already_resident else None
                    guarded = select_attention_config(profiles, expected_reuse=calls, max_resident_bytes=budget)
                    baseline = "resident-packed-online" if already_resident else "packed-online"
                    scenario = "already-resident" if already_resident else "first-batch"
                    for policy, chosen in (("nearest-coverage", nearest.name),
                                           ("no-residency-for-one-call", guarded.name), ("csr-online", baseline)):
                        observations = []
                        for timings, residency in trials:
                            measured = {
                                name: values[-1] + (0 if already_resident else residency.get(name, {}).get("setup_us", 0))
                                for (count, name), values in timings.items() if count == calls
                            }
                            best = min(measured.values())
                            actual = measured[chosen]
                            observations.append((actual, 100 * (actual / best - 1),
                                                 100 * (1 - actual / measured[baseline])))
                        writer.writerow((mask, round(edge_coverage, 6), donor, scenario, calls, policy, chosen,
                                         *(round(median(values), 3) for values in zip(*observations))))


if __name__ == "__main__":
    main()
