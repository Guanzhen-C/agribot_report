import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .parked_scene import MountedArm
from .train_wide_reachable_flow import ANGULAR_WEIGHT_M, bounded_residual, twist_jacobian


class ReachableFlowTest(unittest.TestCase):
    def test_analytic_jacobian_matches_measured_native_pose(self):
        model = MountedArm.__new__(MountedArm)
        axes = np.eye(3)
        model.parts = [(np.array([.25,0.,.14]),Rotation.identity(),None)]
        model.parts += [(np.array([.05,.04,.12]),Rotation.from_euler("xyz",[.3,.2,.1]),axis)
                        for axis in (*axes,*axes)]
        model.parts.append((np.zeros(3),Rotation.identity(),None))
        q = np.array([.4,-.6,1.,.5,-.2,.3])
        p, r = model.pose(q)
        numeric = []
        for d in np.eye(6)*1.e-7:
            q1, r1 = model.pose(q+d)
            numeric.append(np.r_[q1-p,ANGULAR_WEIGHT_M*(r1*r.inv()).as_rotvec()]/1.e-7)
        np.testing.assert_allclose(twist_jacobian(model,q),np.array(numeric).T,atol=1.e-6)

    def test_proportional_infeasible_delta_has_finite_gradient(self):
        matrix = torch.eye(6).repeat(2,1,1)
        low,high = torch.full((2,6),-.1),torch.full((2,6),.1)
        target = torch.tensor([[.05,0.,0.,0.,0.,0.],[.23,0.,0.,0.,0.,0.]],requires_grad=True)
        residual = bounded_residual(matrix,low,high,target)
        self.assertAlmostEqual(float(residual[0]),0.,places=5)
        self.assertAlmostEqual(float(residual[1]),.13,places=5)
        residual.sum().backward()
        self.assertTrue(bool(torch.isfinite(target.grad).all()))


if __name__=="__main__":
    unittest.main()
