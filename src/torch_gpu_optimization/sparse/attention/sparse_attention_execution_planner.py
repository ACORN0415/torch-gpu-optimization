"""Choose among calibrated CSR attention paths for a reuse horizon."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class AttentionExecutionCost:
    """Measured costs for an execution path on the caller's workload and device.

    Setup includes any remaining CPU preparation and GPU upload. A plan that
    is already resident has zero setup cost. The memory estimate is the
    persistent GPU allocation for keeping the plan, excluding transient buffers.
    """

    name: str
    setup_us: float
    call_us: float
    resident_bytes: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Expected a nonempty execution path name")
        if not isfinite(self.setup_us) or self.setup_us < 0:
            raise ValueError("Expected a finite nonnegative setup cost")
        if not isfinite(self.call_us) or self.call_us <= 0:
            raise ValueError("Expected a finite positive per-call cost")
        if type(self.resident_bytes) is not int or self.resident_bytes < 0:
            raise ValueError("Expected a nonnegative persistent GPU allocation")

    def total_us(self, expected_reuse):
        return self.setup_us + expected_reuse * self.call_us


def select_attention_config(candidates, *, expected_reuse, max_resident_bytes=None):
    """Return the cheapest feasible profile for this device and input.

    Profiles should use the same timing mode and workload. Ties prefer the
    smaller persistent allocation and then preserve caller order.
    """
    if type(expected_reuse) is not int or expected_reuse < 1:
        raise ValueError("Expected a positive number of calls")
    if max_resident_bytes is not None and (
        type(max_resident_bytes) is not int or max_resident_bytes < 0
    ):
        raise ValueError("Expected a nonnegative persistent GPU memory budget")
    eligible = (
        cost for cost in candidates
        if max_resident_bytes is None or cost.resident_bytes <= max_resident_bytes
    )
    selected = min(eligible, key=lambda cost: (cost.total_us(expected_reuse), cost.resident_bytes),
                   default=None)
    if selected is None:
        raise ValueError("No execution path fits the persistent GPU memory budget")
    return selected
