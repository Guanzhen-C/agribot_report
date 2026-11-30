import unittest

import numpy as np

from task_vla_wire import Action
from vla_wire import DEPTH_ROI
from .orchard_phase_probe import MIN_SPACING_NS
from .orchard_sparse_depth_fit import batches, depth_variant, direction, measured_pair, near, pair_result, summarize


def frame(stamp, lateral=0.):
    d = np.full((480, 640), 2., dtype=np.float32)
    d[DEPTH_ROI][12:19, 16:23] = .143
    return dict(wrist_depth_m=d, tcp_in_base=np.array([.4, lateral, .6, 0., 0., 0., 1.]),
                base_in_world=np.array([12., 3., 0., 0., 0., 0., 1.]),
                joints=np.zeros(8), depth_ns=stamp, overview_ns=stamp)


def record(lateral):
    return dict(context=dict(jaw_offset_m=lateral), origin=frame(0, lateral)["tcp_in_base"].tolist())


def decision(action, accepted=True):
    return dict(action=action.name, accepted=accepted)


class SparseDepthTests(unittest.TestCase):
    def test_direction_matches_teacher_not_wrong_advance(self):
        self.assertEqual([direction(v) for v in (-.002, -.0009, 0., .001, .006)],
                         [Action.RIGHT, Action.ADVANCE, Action.ADVANCE, Action.LEFT, Action.LEFT])
        for invalid in (np.nan, np.inf, .014):
            with self.assertRaises(ValueError):
                direction(invalid)

    def test_same_pose_pair_checks_motion_and_joint_timing(self):
        a, b = frame(100, .000725), frame(100+MIN_SPACING_NS, .000726)
        proof = measured_pair(a, b, record(0.))
        self.assertEqual(proof["action"], "ADVANCE")
        self.assertLess(proof["tcp_change_m"], 2e-6)
        self.assertEqual(proof["changed_near_cells"], 0)
        pose = frame(b["depth_ns"], -.001)
        for bad in (pose, b|dict(overview_ns=a["overview_ns"]), b|dict(depth_ns=a["depth_ns"]),
                    b|dict(joints=np.ones(8)*.002)):
            with self.assertRaisesRegex(ValueError, "fresh frames"):
                measured_pair(a, bad, record(0.))
        with self.assertRaisesRegex(ValueError, "teacher action"):
            measured_pair(frame(a["depth_ns"], .0012), frame(b["depth_ns"], .0012), record(0.))

    def test_stress_is_sparse_far_substitution_without_mutation(self):
        source = frame(1)
        original = source["wrist_depth_m"].copy()
        degraded = depth_variant(source, np.random.default_rng(5), 2)["wrist_depth_m"]
        delta = original != degraded
        self.assertEqual(delta.sum(), 2)
        self.assertTrue(near(original[delta]).all())
        self.assertTrue((degraded[delta] > .18).all())
        self.assertEqual(delta[DEPTH_ROI].sum(), 2)
        np.testing.assert_array_equal(source["wrist_depth_m"], original)

    def test_spatial_baseline_does_not_bridge_a_non_pinhole_gap(self):
        source = frame(1)
        roi = source["wrist_depth_m"][DEPTH_ROI]
        roi[14, 18] = 2.
        roi[17, 20:22] = 2.
        repaired = depth_variant(source)["wrist_depth_m"][DEPTH_ROI]
        self.assertAlmostEqual(float(repaired[14, 18]), .143)
        np.testing.assert_array_equal(repaired[17, 20:22], 2.)

    def test_training_schedule_repeats_same_contexts_and_balances_labels(self):
        data = []
        for t in range(3):
            for a in (Action.LEFT, Action.RIGHT, Action.ADVANCE):
                x = np.zeros((3, 3, 256, 256), np.uint8)
                s = np.zeros(30, np.float32)
                rgb = np.zeros((480, 640, 3), np.uint8)
                row = frame(1)|dict(wrist_rgb=rgb, overview_rgb=rgb)
                data.append((dict(tree=t, action=a.name, context=dict(index=int(a))), [row, row], [(x,s), (x,s)]))
        schedules = [[entry[-1] for entry in batches(data, 12, 8)] for _ in range(2)]
        self.assertEqual(*schedules)
        self.assertEqual([entry[-1] for entry in schedules[0]], [0, 1, 0, 2, 0, 4]*2)
        self.assertEqual([entry[-2] for entry in schedules[0]], ["LEFT", "RIGHT", "ADVANCE"]*4)
        with self.assertRaisesRegex(ValueError, "Every training tree"):
            list(batches(data[:-1], 12, 8))

    def test_reports_agreement_and_safety_separately(self):
        left, right, advance = map(decision, (Action.LEFT, Action.RIGHT, Action.ADVANCE))
        outcomes = [pair_result("LEFT", [left, left]), pair_result("RIGHT", [advance, advance]),
                    pair_result("RIGHT", [right, decision(Action.RIGHT, False)])]
        self.assertEqual([p["correct_pair"] for p in outcomes], [True, False, False])
        self.assertEqual([p["false_advance"] for p in outcomes], [False, True, False])
        rows = [dict(tree=t, action=a, measured=dict(result=o)) for t,a,o in
                zip((1,1,2), ("LEFT","RIGHT","RIGHT"), outcomes, strict=True)]
        metrics = summarize(rows, "measured")
        self.assertEqual(metrics["wrong_consensus"], 1)
        self.assertEqual(metrics["correct_frames"], 3)
        self.assertEqual(metrics["trees_with_both_lateral_actions"], 0)
        self.assertEqual(metrics["tree_weighted"]["correct_pair"], .25)

    def test_native_topology_separates_contour_turnover_from_interior_holes(self):
        from .orchard_sparse_depth_figure import topology

        first = np.full((10, 10), 2., np.float32)
        first[2:8, 2:8] = .143
        second = first.copy()
        second[2,2] = second[5,5] = 2.
        result = topology(first, second)
        self.assertEqual((result["changes"],result["contour_changes"],result["interior_changes"]), (2,1,1))

    def test_tree_effect_weights_trees_not_contexts(self):
        from .orchard_sparse_depth_audit import paired_effect

        a = [dict(tree=t, site=str(t), context=i, paths=[str(i)], action="LEFT",
                  measured=dict(result=dict(correct_pair=flag)))
             for i,(t,flag) in enumerate(((1,0),(1,0),(1,1),(2,1)))]
        b = [k|dict(measured=dict(result=dict(correct_pair=flag))) for k,flag in zip(a, (1,1,1,0), strict=True)]
        proof = paired_effect(a,b,"correct_pair")
        self.assertAlmostEqual(proof["tree_weighted_delta"], -1./6.)
        self.assertEqual((proof["positive_trees"],proof["negative_trees"]),(1,1))
        with self.assertRaises(ValueError):
            paired_effect(a,b[::-1],"correct_pair")


if __name__ == "__main__":
    unittest.main()
