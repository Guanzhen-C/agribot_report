from types import SimpleNamespace
import unittest

import numpy as np

from . import limit_guarded_native_vla as guard


BOUNDS = (np.full(8,-1.),np.ones(8))


def path(*sixth_joint, steps=4, fourth=None):
    samples = np.zeros((len(sixth_joint),8))
    samples[:,5] = sixth_joint
    if fourth is not None:
        samples[:,3] = fourth
    return SimpleNamespace(samples=samples,segments=[None]*steps)


class StockReserveTest(unittest.TestCase):
    def select(self,plans):
        certified = []

        def compile(unchanged, native_collision):
            i, = unchanged
            if native_collision:
                certified.append(i)
            result = plans[i][int(native_collision)]
            if isinstance(result,Exception):
                raise result
            return result

        def order(_samples,indices):
            return [i for i,_ in indices]

        choice,details = guard.select([[i] for i in range(len(plans))],compile,BOUNDS,order)
        return choice,details,certified

    def test_preserves_consensus_when_actuator_clearance_is_not_at_risk(self):
        current,other = path(.5,.6),path(.5,.25)
        selected,details,asked = self.select([(current,current),(other,other)])
        self.assertEqual((selected,details["reserve_axes"],asked),(0,[],[0]))

    def test_rank_and_compare_exact_candidates_near_wrist_limit_then_check_collision(self):
        incumbent,best,safe = path(.954,.982),path(.954,.962),path(.954,.970)
        selected,details,asked = self.select([(incumbent,incumbent),(best,ValueError("branch")),(safe,safe)])
        self.assertEqual((selected,details["reserve_axes"],asked),(2,[6],[1,2]))

    def test_does_not_dispatch_native_collision_truncated_prefix_without_recovery(self):
        candidate = path(.991,.991,.984)
        clipped = path(.991,.991,steps=1)
        selected,details,asked = self.select([(candidate,clipped)])
        self.assertEqual((selected,asked),(None,[0]))
        self.assertTrue(details["kinematic"][0]["guard_admitted"])
        self.assertFalse(details["collision"][0]["guard_admitted"])

    def test_require_margin_per_axis_without_trading_one_joint_for_another(self):
        candidate = path(.991,.988, fourth=[-.53,-.985])
        selected,details,asked = self.select([(candidate,candidate)])
        self.assertEqual((selected,asked),(None,[]))
        self.assertFalse(details["kinematic"][0]["guard_admitted"])
