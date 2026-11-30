import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .continuous_chunk import HORIZON, MAX_GAP_M, integrate
from .continuous_time_scaling import Denied, compile_timed_prefix
from .native_joint_chunk import NativeChunk
from .native_joint_policy_wire import cert_solver,check_certificate
from .parked_scene import MountedArm


class NativeJointChunkTest(unittest.TestCase):
    def setUp(self):
        self.model = NativeChunk.__new__(NativeChunk)
        arm = MountedArm.__new__(MountedArm)
        origin = Rotation.identity()
        arm.parts = [(np.zeros(3),origin,None)]
        arm.parts += [(np.array([.04,0.,.02]),origin,axis)
                      for axis in (*np.eye(3),*np.eye(3))]
        arm.parts.append((np.zeros(3),origin,None))
        arm.lower,arm.upper = np.full(6,-1.),np.ones(6)
        self.model.arm,self.model.rate_step = arm,np.full(6,.125)
        self.anchor = np.array([.3,-.25,.1,.08,.4,-.2])
        p,r = arm.pose(self.anchor)
        self.packet = np.r_[p,r.as_quat(),MAX_GAP_M,self.anchor]

    def test_recorded_joint_labels_reproduce_the_wire_and_its_branch(self):
        expected = self.anchor + np.linspace(.001,.01,HORIZON)[:,None]*np.array([1.,-2.,1.,0.,.5,-.5])
        q = np.c_[expected,np.full((HORIZON,2),.005)]
        labels = self.model.encode(self.anchor,q)
        actions,path,n = self.model.decode(self.packet,labels)
        self.assertEqual(n,0)
        np.testing.assert_allclose(path,expected,atol=1.e-8)
        self.assertEqual(check_certificate(self.model,self.packet,actions,path).shape,(16,6))
        goals = integrate(self.packet[:8],actions)
        np.testing.assert_allclose(goals[:,7],.010,atol=1.e-8)

    def test_contracts_into_the_manifold_and_rejects_false_certificate(self):
        actions,path,n = self.model.decode(self.packet,np.full((HORIZON,7),5.))
        self.assertGreater(n,0)
        self.assertTrue(np.all(path<=self.model.arm.upper))
        check_certificate(self.model,self.packet,actions,path)
        altered = path.copy()
        altered[1,0] -= .005
        with self.assertRaises(ValueError):
            check_certificate(self.model,self.packet,actions,altered)

    def test_original_collision_veto_still_refuses_a_certified_path(self):
        raw = np.zeros((HORIZON,7))
        raw[:,2] = .09
        raw[:,6] = 1.
        actions,path,_ = self.model.decode(self.packet,raw)
        start = np.r_[self.anchor,MAX_GAP_M/2.,MAX_GAP_M/2.]
        guard = []
        def collision(q):
            guard.append(q)
            return len(guard)==1
        with self.assertRaisesRegex(Denied,"retimed setpoint intersects"):
            compile_timed_prefix(self.packet[:8],actions,1,1,start,
                np.r_[self.model.arm.lower,0.,0.],np.r_[self.model.arm.upper,MAX_GAP_M/2.,MAX_GAP_M/2.],
                np.r_[np.full(6,3.14),.05,.05],cert_solver(self.packet[:8],actions,path),collision,self.model.arm.pose)
        self.assertEqual(len(guard),2)


if __name__=="__main__":
    unittest.main()
