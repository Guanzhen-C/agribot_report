import unittest

from .stage_budget import checks_in_budget


ANGLES = ((0., -.2), (-.6, -.2), (.6, -.2), (0., .2))
ORDER = (2, 1, 3, 0)
TIMEOUT = dict(labels=[1, 1, 1, 0], details={"stow_after_release": "motion planning code -6"})
NO_APPROACH = dict(labels=[0, None, None, None], details={"approach": "IK code -31"})
PASS = dict(labels=[1, 1, 1, 1], details={})


class StageBudgetTest(unittest.TestCase):
    def attempted(self, outcomes, budget=4, witness=ANGLES[1]):
        pool = iter(outcomes)
        return list(checks_in_budget(ORDER, ANGLES, budget, lambda *_: next(pool), witness))

    def test_retries_witness_and_skips_one_unattempted_direction(self):
        result = self.attempted([NO_APPROACH, TIMEOUT, TIMEOUT, NO_APPROACH])
        self.assertEqual([r["angle"] for r in result], [ANGLES[i] for i in (2, 1, 1, 3)])
        self.assertEqual([r["repeat"] for r in result], [False, False, True, False])
        self.assertEqual([r["planning_attempt"] for r in result], [1, 2, 3, 4])
        self.assertEqual([r["reserve_retry"] for r in result], [False, True, False, False])

    def test_accepts_only_a_fresh_completed_chain(self):
        result = self.attempted([NO_APPROACH, TIMEOUT, PASS])
        self.assertEqual(len(result), 3)
        self.assertTrue(result[-1]["repeat"])
        self.assertEqual(result[-1]["labels"], [1]*4)

    def test_does_not_retry_ik_failure_or_change_order_without_active_witness(self):
        for witness, outcome in ((None, TIMEOUT), (ANGLES[3], TIMEOUT), (ANGLES[1], NO_APPROACH),
                                 (ANGLES[1], dict(labels=[1, 1, 1, 0], details={"stow_after_release": "collision"}))):
            with self.subTest(witness=witness, outcome=outcome):
                result = self.attempted([NO_APPROACH, outcome, NO_APPROACH, NO_APPROACH], witness=witness)
                self.assertEqual([r["angle"] for r in result], [ANGLES[i] for i in ORDER])
                self.assertFalse(any(r["reserve_retry"] for r in result))

    def test_budget_cannot_be_extended_even_with_a_witness(self):
        result = self.attempted([NO_APPROACH, TIMEOUT], budget=2)
        self.assertEqual(len(result), 2)
        self.assertFalse(result[-1]["reserve_retry"])
