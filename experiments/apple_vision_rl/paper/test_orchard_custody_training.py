from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from task_vla_wire import Action

from .orchard_branch_matched_fit import REFERENCE_LENGTH_M, SHORT, normalized
from .orchard_custody_capture import travel_witness
from .orchard_custody_fit import TRANSFER, check_schedules, sample_indices, transfer_start
from .orchard_retreat_input_cross import cross


class MatchedTransferSchedule(unittest.TestCase):

    def test_only_matched_transition_rows_change_with_the_corpus(self):
        tail = [Action.DETACH, *TRANSFER, Action.STOW, Action.FINISH]
        legacy = np.asarray([*list(Action)[:7], *tail])
        fresh = np.asarray([Action.PREGRASP, Action.ADVANCE, Action.CLOSE, *tail])
        entries = [(1, legacy, "legacy"), (10, fresh, "measured"), (11, fresh, "measured")]
        original = list(sample_indices(entries, False, 16, 191))
        longer = list(sample_indices(entries, False, 32, 191))
        alternative = list(sample_indices(entries, True, 16, 191))
        self.assertEqual(original, longer[:16])
        check_schedules(longer, alternative)
        self.assertEqual({j for row in alternative if row["paired"] for j, _ in row["indices"][:2]}, {1, 2})
        self.assertEqual([u["actions"][:2] for u in alternative[:4:2]], [
            ["RETREAT", "MOVE_TO_TRAY"], ["MOVE_TO_TRAY", "RELEASE"]])
        alternative[-1]["indices"][0] = (1, 2)
        with self.assertRaisesRegex(ValueError, "rehearsal samples identical"):
            check_schedules(original, alternative)

    def test_ambiguous_or_incomplete_transfer_is_not_a_pair(self):
        self.assertEqual(transfer_start([Action.DETACH, *TRANSFER]), 1)
        for bad in (TRANSFER+TRANSFER, TRANSFER[:2]):
            with self.assertRaises(ValueError):
                transfer_start(bad)


class CustodyFrameAdmission(unittest.TestCase):

    def test_physical_frame_must_belong_to_the_logged_decision(self):
        with TemporaryDirectory() as directory:
            source = Path(directory)/"step.npz"
            image = np.zeros((480, 640, 3), np.uint8)
            np.savez_compressed(source, wrist_rgb_stamp_ns=1_010_000_000, depth_stamp_ns=1_000_000_000,
                overview_stamp_ns=1_070_000_000, base_in_world=[0., 0., 0., 0., 0., 0., 1.],
                tcp_in_base=[0., 0., .4, 0., 0., 0., 1.], joint_positions=np.zeros(8),
                wrist_rgb=image, overview_rgb=image, wrist_depth_m=np.ones(image.shape[:2], np.float32))
            decision = dict(wrist_stamp_ns=1_000_000_000, overview_stamp_ns=1_070_000_000)
            self.assertEqual(travel_witness(source, decision)[0]["stamp_ns"], 1_000_000_000)
            with self.assertRaisesRegex(ValueError, "causal"):
                travel_witness(source, decision | dict(wrist_stamp_ns=1_200_000_000))


class RetreatFeedbackTests(unittest.TestCase):

    def test_measured_short_completion_only_changes_the_two_travel_features(self):
        d = np.hypot(*SHORT)
        source = np.zeros(30, np.float32)
        source[22], source[24] = 4., 2.
        source[25], source[29] = d/.10, 4.*d/.10
        updated, why = normalized(source, SHORT, d)
        self.assertEqual(why, "normalized_physical_travel")
        self.assertAlmostEqual(updated[25]*.10, REFERENCE_LENGTH_M, places=7)
        self.assertTrue(np.array_equal(np.flatnonzero(updated != source), [25, 29]))
        self.assertEqual(normalized(source, SHORT, d/2.)[1], "unqualified_measurement")
        self.assertIs(normalized(source, (.05,.03), d)[0], source)
        source[22] = 0.
        self.assertIs(normalized(source, SHORT, d)[0], source)

    def test_crossed_depth_keeps_its_own_summary_and_does_not_mutate(self):
        shape = (3, 3, 2, 2)
        good = dict(views=np.zeros(shape, np.uint8), state=np.zeros(30, np.float32))
        bad = dict(views=np.ones(shape, np.uint8), state=np.arange(1,31, dtype=np.float32))
        views, state = cross(good, bad, (1,0,1,1,1))
        self.assertTrue(np.all(views[[0,2]] == 1))
        self.assertTrue(np.all(views[1] == 0))
        self.assertTrue(np.all(state[26:28] == 0))
        self.assertTrue(np.array_equal(bad["state"], np.arange(1,31)))
