import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .continuous_time_scaling import MAX_PREFIX_NS, RATE_FRACTION, compile_timed_prefix


def fk(q):
    return np.array([.01*q[0],.0,.4]), Rotation.from_euler("z",q[1])


def ik(target, quat, seed):
    return np.r_[target[0]/.01,Rotation.from_quat(quat).as_rotvec()[2],np.zeros(4)]


class TimeScaleTests(unittest.TestCase):
    def setUp(self):
        self.anchor = np.r_[0.,0.,.4,0.,0.,0.,1.,.016]
        self.measured = np.r_[np.zeros(6),.008,.008]
        self.actions = np.tile([.01,0.,0.,0.,0.,.04,.016],(16,1))
        self.lower,self.upper = np.r_[np.full(6,-3.),0.,0.], np.r_[np.full(6,3.),.0089,.0089]
        self.rate = np.r_[np.full(6,3.14),.05,.05]

    def compile(self, *, now=100, collision=lambda q:True, kinematics=fk, solve=ik):
        return compile_timed_prefix(self.anchor,self.actions,100,now,self.measured,self.lower,
                                    self.upper,self.rate,solve,collision,kinematics)

    def test_slow_first_target_remains_exact_and_within_stock_rate(self):
        result = self.compile()
        self.assertEqual(len(result.segments),1)
        self.assertGreater(result.delays.sum(),.1)
        self.assertLessEqual(round(result.delays.sum()*1.e9),MAX_PREFIX_NS)
        self.assertTrue(np.all(abs(np.diff(result.samples,axis=0))/.02 <= RATE_FRACTION*self.rate + 1.e-10))
        np.testing.assert_allclose(fk(result.samples[-1,:6])[0],[.01,0.,.4],atol=1.e-10)
        self.assertAlmostEqual(fk(result.samples[-1,:6])[1].as_rotvec()[-1],.04)
        self.assertIn("execution horizon",result.skipped)

    def test_checks_interior_collisions_and_geometric_departure(self):
        with self.assertRaisesRegex(ValueError,"native collision"):
            self.compile(collision=lambda q:not .4<q[0]<.6)

        def bowed(q):
            xy,rot = fk(q)
            return xy+np.r_[0.,.016*q[0]*(1.-q[0]),0.],rot

        with self.assertRaisesRegex(ValueError,"predicted Cartesian corridor"):
            self.compile(kinematics=bowed)

    def test_rejects_wrong_endpoint_and_stale_input(self):
        with self.assertRaisesRegex(ValueError,"stale|Stale"):
            self.compile(now=1_000_000_000)
        with self.assertRaisesRegex(ValueError,"Cartesian corridor"):
            self.compile(solve=lambda a,b,c:ik(a,b,c)+np.r_[.025,np.zeros(5)])

    def test_refuses_unsafe_tail_after_first_complete_setpoint(self):
        self.actions[0,0] = .001
        self.actions[1,0] = .045
        result = self.compile()
        self.assertEqual(len(result.segments),1)
        self.assertIn("TCP",result.skipped)
        self.assertAlmostEqual(result.samples[-1,0],.1)
