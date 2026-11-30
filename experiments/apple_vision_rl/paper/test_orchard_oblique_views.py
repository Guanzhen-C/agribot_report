"""Geometry and accounting invariants for the phase-triggered oblique probe."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .orchard_oblique_evidence import paired_stats, verify_scores
from .orchard_oblique_views import MENU, OFFSETS, PIVOT_M, LATERAL_M, contexts, destinations
from .orchard_phase_probe import RETRACTION_M
from .orchard_pregrasp_scores import native_output


class ObliqueViewsTest(unittest.TestCase):
    def test_same_translation_separates_aim_from_motion_in_an_arbitrary_tool_frame(self):
        frame = Rotation.from_euler("xyz",[.3,-.7,.9])
        origin = np.r_[[.22,-.43,.55],frame.as_quat()]
        dest = {k:np.asarray(v) for k,v in destinations(origin).items()}
        pivot = origin[:3]+frame.apply([0.,0.,PIVOT_M])
        np.testing.assert_allclose(dest["stay"],origin)
        np.testing.assert_allclose(dest["retreat"][:3]-origin[:3],frame.apply([0.,0.,-RETRACTION_M]))
        for side, sign in (("minus",-1.),("plus",1.)):
            a,b = dest["oblique_"+side],dest["aimed_"+side]
            np.testing.assert_allclose(a[:3],b[:3])
            np.testing.assert_allclose(frame.inv().apply(b[:3]-origin[:3]),[0.,sign*LATERAL_M,-RETRACTION_M],atol=1e-12)
            np.testing.assert_allclose(a[3:],origin[3:])
            target = (pivot-b[:3])/np.linalg.norm(pivot-b[:3])
            np.testing.assert_allclose(Rotation.from_quat(b[3:]).apply([0.,0.,1.]),target)
            self.assertLess((frame.inv()*Rotation.from_quat(b[3:])).magnitude(),.13)

    def test_registration_can_be_replayed_and_offsets_dont_drop_controls(self):
        row = contexts(258)
        self.assertEqual(row,contexts(258))
        self.assertEqual({r["jaw_offset_m"] for r in row},set(OFFSETS))
        self.assertEqual(len({r["order"][0] for r in row}),len(OFFSETS))
        for c in row:
            self.assertCountEqual(c["order"],MENU)

    def test_rescue_requires_both_baselines_and_unavailable_is_not_a_score(self):
        def row(tree, **labels):
            return dict(tree=tree,context={"index":0},trigger="premature_close",outcomes=labels,
                        choice_status={a:"measured" for a in labels},first={})

        full = dict.fromkeys(MENU,False)|{"aimed_plus":True}
        score = paired_stats([row(258,**full),row(41,stay=False,aimed_plus=True),row(52,stay=True,retreat=False),
                              row(99,oblique_plus=True,aimed_plus=False)])
        self.assertEqual(score["both_baselines_measured"],2)
        self.assertEqual(score["full_menu_measured"],1)
        self.assertEqual(score["baseline_pass"],1)
        self.assertEqual(score["expanded_only_trees"],[258])
        self.assertEqual(score["same_translation"]["plus"],
                         dict(paired=2,aim_only=1,fixed_only=1,both_yes=0))
        self.assertEqual(score["per_option"]["retreat"]["status"]["not_attempted"],2)

    def test_receipt_cannot_replace_native_label_or_exposure(self):
        from task_vla_wire import Action

        val = np.zeros(len(Action))
        val[Action.ADVANCE] = .3
        f = dict(depth_ns=160_000_000,overview_ns=159_000_000,tcp_in_base=np.r_[[0.]*6,1.])
        vote = native_output(val,.12)|dict(wrist_ns=f["depth_ns"],overview_ns=f["overview_ns"],
                                           tcp=f["tcp_in_base"].tolist())
        verify_scores(f,vote)
        for changed in (dict(action="CLOSE"),dict(accepted=False),dict(wrist_ns=160_000_001),dict(margin=.12)):
            with self.assertRaises(ValueError):
                verify_scores(f,vote|changed)


if __name__=="__main__":
    unittest.main()
