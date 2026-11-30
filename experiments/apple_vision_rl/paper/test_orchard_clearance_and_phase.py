"""Exercise admission, exact scorer replay, and the new pregrasp agreement guards."""

import math
import unittest

from .orchard_clearance_pair_evidence import replay, unavailable_settle_measurements
from .orchard_clearance_policy_pair import enrollment
from .orchard_phase_probe import MIN_SPACING_NS, agree


class Admission(unittest.TestCase):
    @staticmethod
    def receipt(mm):
        nomination=dict(tree=2,site="fruit",selected=dict(camera=["park"]))
        registered=dict(tree=2,site="fruit",methods=nomination["selected"])
        proof=dict(tree=2,site="fruit",robust_joint=True)
        margin=dict(tree=2,site="fruit",layout="central",both_legs_clear_mm=mm,development_residual_example_mm=45.69)
        return dict(records=[registered],parks=dict(park=proof)),dict(rows=[nomination]),dict(park=margin)

    def test_clearance_not_rounded_down(self):
        low=self.receipt(45)
        high=self.receipt(46)
        self.assertEqual(enrollment("central",*low,[])[0]["status"],"route_reserve_veto")
        self.assertEqual(enrollment("central",*high,[])[0]["status"],"enrolled")

    def test_does_not_reenroll_a_previously_attempted_tree(self):
        self.assertEqual(enrollment("central",*self.receipt(60),[2])[0]["status"],"previous_mobile_exposure")

    def test_two_scores_use_the_same_duration_and_collision_checks(self):
        scores=dict(learned={1:.9,2:.5},projected={1:.1,2:.8})
        bank=dict(forecasts=[dict(index=i,kind="switch",remaining_s=t,certified=True) for i,t in [(1,10.1),(2,8.9)]])
        rerun=replay(dict(scores=scores),bank)
        self.assertEqual([q["index"] for q in rerun.values()],[2,2])
        self.assertEqual([q["remaining_s"] for q in rerun.values()],[8.9,8.9])

    def test_nonfinite_start_is_unavailable_not_zero_motion(self):
        d=dict(runs=[dict(outcome="startup_or_ingress",mobile=dict(full_task=False),
              view=dict(settle_timeout=dict(base_speed=math.nan,base_yaw_rate=math.nan)))])
        result=unavailable_settle_measurements(d)["runs"][0]["view"]["settle_timeout"]
        self.assertIsNone(result["base_speed"])
        self.assertCountEqual(result["unavailable"],["base_speed","base_yaw_rate"])


class GenuineVotes(unittest.TestCase):
    @staticmethod
    def votes():
        return [dict(wrist_ns=t,overview_ns=t,tcp=[0.,0.,0.],action="ADVANCE",accepted=True,margin=.12)
                for t in (10_000_000,10_000_000+MIN_SPACING_NS)]

    def test_both_original_margins_remain_required(self):
        a,b=self.votes()
        self.assertTrue(agree([a,b],.12))
        self.assertFalse(agree([a,b|dict(margin=.11)],.12))
        self.assertFalse(agree([a,b|dict(action="RIGHT")],.12))

    def test_no_reuse_or_movement_between_confirmation_frames(self):
        a,b=self.votes()
        self.assertFalse(agree([a,a],.12))
        self.assertFalse(agree([a,b|dict(overview_ns=0)],.12))
        self.assertFalse(agree([a,b|dict(tcp=[.004,0.,0.])],.12))
