"""Verify disjoint data enrollment and cost-aware context-only decision mechanics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .orchard_pregrasp_fit import decision, first_features, result, stats, tree_weights
from .orchard_pregrasp_pairs import CHOICES, JAW_OFFSETS_M, contexts, split
from .orchard_pregrasp_scores import native_output, pack


class PairedCohort(unittest.TestCase):
    def test_trees_are_indivisible_and_stable_across_input_order(self):
        ids=list(range(18))
        a=split(ids)
        self.assertEqual(a,split(reversed(ids)))
        self.assertEqual({k:len(x) for k,x in a.items()},dict(train=12,calibration=3,test=3))
        self.assertEqual(sorted(t for t in a.values() for t in t),ids)
        with self.assertRaises(ValueError):
            split(ids+[10_001])

    def test_every_native_context_has_both_actions_with_counterbalanced_order(self):
        cases=contexts(229)
        self.assertCountEqual([q["jaw_offset_m"] for q in cases],JAW_OFFSETS_M)
        self.assertEqual(len({tuple(q["order"]) for q in cases}),2)
        self.assertTrue(all(set(q["order"])==set(CHOICES) for q in cases))

    def test_sampling_multiple_frames_does_not_increase_a_trees_weight(self):
        rows=[dict(tree=21),dict(tree=21),dict(tree=48)]
        np.testing.assert_allclose(tree_weights(rows),[.25,.25,.5])


class OfflineAction(unittest.TestCase):
    def test_time_cost_can_outweigh_the_more_likely_action(self):
        self.assertEqual(decision([.71,.89],[1.,5.]),"stay")
        self.assertEqual(decision([.21,.89],[1.,5.]),"retreat")
        self.assertEqual(decision([.01,.15],[1.,5.]),"stop")
        with self.assertRaises(ValueError):
            decision([.1,np.nan],[1.,4.])

    def test_measured_outcome_does_not_give_credit_for_a_stop(self):
        row=dict(tree=1,options=dict(stay=dict(accepted_pair=False,measured_s=1.),
                 retreat=dict(accepted_pair=True,measured_s=5.)))
        self.assertFalse(result(row,"stop")["legal"])
        self.assertAlmostEqual(stats([row],[result(row,"retreat")])["tree_weighted_utility"],.625)

    def test_native_margin_never_relaxes(self):
        from task_vla_wire import Action

        scores=np.zeros(len(Action),dtype=np.float32)
        scores[Action.ADVANCE]=.119
        self.assertFalse(native_output(scores,.12)["accepted"])
        scores[Action.ADVANCE]=.121
        self.assertTrue(native_output(scores,.12)["accepted"])

    def test_pack_uses_measured_joint_geometry_with_original_input_contract(self):
        from task_vla_wire import Action, RESEARCH_SCHEMA, STATE_DIMS, VIEW_SHAPE

        f=dict(wrist_rgb=np.zeros((480,640,3),np.uint8),wrist_depth_m=np.full((480,640),.13,np.float32),
               overview_rgb=np.zeros((480,640,3),np.uint8),tcp_in_base=np.array([.5,.3,.4,0,0,0,1.]),
               joints=np.array([0,0,0,0,0,0,.0089,.0089]))
        views,state=pack(f,RESEARCH_SCHEMA)
        self.assertEqual(views.shape,VIEW_SHAPE)
        self.assertEqual(state.shape,(STATE_DIMS[RESEARCH_SCHEMA],))
        self.assertTrue(np.isfinite(state).all())
        with tempfile.TemporaryDirectory() as directory:
            initial=Path(directory)/"initial.npz"
            np.savez_compressed(initial,**f)
            row=dict(first=dict(scores=[0.]*len(Action),margin=.03),initial=dict(path=str(initial)),
                     options=dict(must_not_read=True))
            feature=first_features(row,"scores_rgbd")
            self.assertEqual(feature.shape,(len(Action)+1+18+18+4,))
            self.assertTrue(np.isfinite(feature).all())
