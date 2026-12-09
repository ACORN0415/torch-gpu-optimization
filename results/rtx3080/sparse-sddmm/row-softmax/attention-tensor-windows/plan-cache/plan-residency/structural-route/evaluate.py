"""Freeze graph-route calibration from prior experiments and score unseen masks."""

import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
from math import log1p
from pathlib import Path
from statistics import median, pstdev


BASELINE = "csr-online-w4"
CSR = ("csr-online-w2", BASELINE)
HYBRID = tuple(f"{mode}-w{warps}" for mode in ("hybrid-mixed", "hybrid-split", "mixed-up-to-64")
               for warps in (2, 4))


@dataclass(frozen=True)
class Condition:
    matrix: str
    width: int
    device: tuple
    features: tuple
    trials: dict

    @property
    def routes(self):
        common = set.intersection(*(set(timing) for timing in self.trials.values()))
        return sorted(common)

    def relative_latency(self, route):
        return median(timing[route] / timing[BASELINE] for timing in self.trials.values())


def load(path):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))

    def condition(row):
        return row["matrix"], int(row["value_width"]), row["gpu"], row["capability"], int(row["sm_count"])

    def seed(row):
        return int(row["seed"])

    for (matrix, width, gpu, capability, sms), rows in groupby(
        sorted(records, key=lambda row: (*condition(row), seed(row))), key=condition,
    ):
        trials = {}
        for trial, entries in groupby(rows, key=seed):
            timings = {}
            for row in entries:
                windows = int(row["window_edges"])
                features = (
                    windows / max(1, int(row["edges"])),
                    windows / max(1, int(row["padded_window_edges"])),
                    log1p(int(row["max_residual_degree"])),
                    log1p(int(row["rows"]) / sms),
                )
                timings[row["mode"]] = float(row["graph_us"])
            trials[trial] = timings
        yield Condition(matrix, width, (gpu, capability, sms), features, trials)


def calibrate(target, training, feature_indices):
    """Predict latency relative to four-warp CSR using three nearest donors."""
    eligible = [donor for donor in training if (donor.width, donor.device) == (target.width, target.device)]
    if not eligible:
        raise ValueError("Missing calibration for target device and value width")
    if not target.features[0]:
        # No eligible Tensor Core windows. Select between the two CSR modes.
        predicted = {route: median(d.relative_latency(route) for d in eligible) for route in CSR}
        return min(predicted, key=predicted.__getitem__), tuple(d.matrix for d in eligible)
    scales = {i: pstdev(donor.features[i] for donor in eligible) or 1.0 for i in feature_indices}

    def distance(donor):
        return sum(((target.features[i] - donor.features[i]) / scales[i]) ** 2 for i in feature_indices)

    donors = sorted(eligible, key=lambda donor: (distance(donor), donor.matrix))[:3]
    predicted = {}
    for route in CSR + HYBRID:
        measurements = [donor.relative_latency(route) for donor in donors if route in donor.routes]
        if measurements:
            predicted[route] = median(measurements)
    return min(predicted, key=predicted.__getitem__), tuple(d.matrix for d in donors)


def evaluate(training, holdout):
    overlap = {c.matrix for c in training} & {c.matrix for c in holdout}
    if overlap:
        raise ValueError(f"Held-out masks overlap training: {sorted(overlap)}")
    for target in holdout:
        coverage, coverage_donors = calibrate(target, training, (0,))
        structure, structural_donors = calibrate(target, training, (0, 1, 2, 3))
        choices = (
            ("csr-w4", BASELINE, ()),
            ("coverage", coverage, coverage_donors),
            ("structure", structure, structural_donors),
        )
        for seed, timings in target.trials.items():
            oracle = min(timings, key=timings.__getitem__)
            for policy, route, donors in choices:
                actual, optimum = timings[route], timings[oracle]
                yield dict(matrix=target.matrix, width=target.width, seed=seed, policy=policy, picked=route,
                           fastest=oracle, picked_us=actual, fastest_us=optimum,
                           regret_pct=round(100 * (actual / optimum - 1), 3),
                           saving_vs_csr_w4_pct=round(100 * (1 - actual / timings[BASELINE]), 3),
                           coverage=round(target.features[0], 6), density=round(target.features[1], 6),
                           donors=" ".join(donors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = list(evaluate(list(load(args.training)), list(load(args.holdout))))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
