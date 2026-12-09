"""CPU checks for lazy, budgeted attention route preparation."""

import unittest

from torch_gpu_optimization.sparse.attention.sparse_attention_execution_planner import (
    AttentionExecutionCandidate, AttentionExecutionCost, prepare_attention_execution,
)


class TestPrepareAttentionExecution(unittest.TestCase):
    def setUp(self):
        self.preparations = []
        self.fast_setup = self.candidate("low-setup", 1, 3, 1)
        self.fast_call = self.candidate("steady", 10, 1, 2)

    def candidate(self, name, setup, per_call, memory):
        def prepare():
            self.preparations.append(name)
            return lambda *args, **kwargs: (args, kwargs)

        return AttentionExecutionCandidate(AttentionExecutionCost(name, setup, per_call, memory), prepare)

    def test_reuse_selects_once_and_passes_arguments(self):
        candidates = iter((self.fast_setup, self.fast_call))
        prepared = prepare_attention_execution(candidates, expected_reuse=10)
        self.assertEqual(prepared.cost.name, "steady")
        self.assertEqual(prepared.run(1, 2, 3, out=4), ((1, 2, 3), {"out": 4}))
        self.assertEqual(prepared.run(5, 6, 7), ((5, 6, 7), {}))
        self.assertEqual(self.preparations, ["steady"])

    def test_budget_excludes_faster_route_before_preparing(self):
        route = prepare_attention_execution((self.fast_setup, self.fast_call),
                                            expected_reuse=10, max_resident_bytes=1)
        self.assertEqual(route.cost.name, "low-setup")
        self.assertEqual(self.preparations, ["low-setup"])

    def test_no_feasible_route_does_not_prepare_anything(self):
        with self.assertRaises(ValueError):
            prepare_attention_execution((self.fast_setup, self.fast_call), expected_reuse=10, max_resident_bytes=0)
        self.assertEqual(self.preparations, [])

    def test_prepare_requires_a_callable_result(self):
        candidate = AttentionExecutionCandidate(AttentionExecutionCost("bad", 0, 1), lambda: None)
        with self.assertRaisesRegex(ValueError, "must return a callable"):
            prepare_attention_execution([candidate], expected_reuse=1)


if __name__ == "__main__":
    unittest.main()
