import unittest

import numpy as np

from task_vla_wire import ANNOTATED_INSTRUCTION, Action

from .orchard_postretreat_diagnostic import classify
from .orchard_vla_postretreat_training_coverage import replay


class ClearPhaseEvidenceTests(unittest.TestCase):

    def evidence(self, top):
        other = Action.RETREAT if top == Action.MOVE_TO_TRAY else Action.MOVE_TO_TRAY
        scores = [-3.] * len(Action)
        scores[top], scores[other] = -.03, -.16
        return [dict(event="task_action_executed", guard_state_after="clear",
                     action="RETREAT", step=7, model="apple_01"),
                dict(event="task_policy_step", guard_state="clear", step=8, model="apple_01",
                     scores=scores, action=top.name, margin=.13, accepted=True,
                     wrist_stamp_ns=1000, model_input="step_08.npz", active_adapter_sha256="adapter")]

    def test_confident_repeated_retreat_is_a_clear_stage_veto(self):
        got = classify(self.evidence(Action.RETREAT))
        self.assertTrue(got["confidence"])
        self.assertFalse(got["stage_legal"])
        self.assertEqual(got["expected_rank"], 2)

    def test_same_fruit_can_be_moved_to_tray(self):
        got = classify(self.evidence(Action.MOVE_TO_TRAY))
        self.assertTrue(got["stage_legal"])
        self.assertEqual(got["expected_rank"], 1)

    def test_cannot_assign_a_stage_to_a_different_fruit_or_absent_proposal(self):
        got = self.evidence(Action.RETREAT)
        self.assertIsNone(classify(got[:1]))
        got[-1]["model"] = "apple_02"
        with self.assertRaisesRegex(ValueError, "unrelated phase or fruit"):
            classify(got)


class SamplerCoverageTests(unittest.TestCase):

    def test_original_sampler_never_draws_fresh_tray_actions_even_if_recorded(self):
        tail = [Action.PREGRASP, Action.ADVANCE, *list(Action)[Action.CLOSE:]]
        annotated = np.asarray(tail)
        legacy = [Action.SELECT_LEFT, Action.SELECT_RIGHT, Action.LEFT, Action.RIGHT, *tail]
        plan = [("old_train", 0, np.asarray(legacy), "legacy"),
                ("old_train", 1, annotated, ANNOTATED_INSTRUCTION),
                ("train", 2, annotated.copy(), ANNOTATED_INSTRUCTION)]
        replayed = replay(plan, steps=6, seed=2317)
        self.assertEqual(replayed["tree_draws"], {"1": 2, "2": 2})
        self.assertEqual(replayed["sampled"]["train"], {"ADVANCE": 1, "CLOSE": 2, "DETACH": 1})
        self.assertNotIn("MOVE_TO_TRAY", replayed["sampled"]["train"])
        self.assertEqual(sum(map(len, replayed["ledger"])), 24)
