from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from .native_fk_loss import TrajectoryFK,demonstrated_progress,trajectory_loss
from .native_joint_chunk import NativeChunk
from .parked_scene import JOINTS


class TeacherProgressTest(unittest.TestCase):
    def test_retreat_is_penalized_without_overriding_an_intended_stationary_stage(self):
        anchor = torch.zeros((2,3))
        expected = torch.tensor([[.04,0.,0.],[0.,0.,0.]])
        action = torch.tensor([[-.01,0.,0.],[.10,.10,0.]],requires_grad=True)
        error = demonstrated_progress(anchor,expected,action)
        error.backward()
        self.assertGreater(error.item(),0.)
        self.assertLess(action.grad[0,0].item(),0.)
        self.assertTrue(torch.all(action.grad[1]==0.))
        self.assertEqual(demonstrated_progress(anchor,expected,expected).item(),0.)

    def test_differentiable_projection_matches_the_original_native_geometry(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"test.urdf"
            robot = ET.Element("robot",name="six_axis_fixture")
            for index,joint in enumerate(["manipulator_mount_joint",*JOINTS,"manipulator_gripper_mount"]):
                node = ET.SubElement(robot,"joint",name=joint)
                ET.SubElement(node,"origin",xyz=".04 .02 .03",rpy=".15 -.2 .1")
                if index in range(1,7):
                    ET.SubElement(node,"axis",xyz=("1 0 0","0 1 0","0 0 1")[index%3])
                    ET.SubElement(node,"limit",lower="-2",upper="2",velocity="3.14")
            ET.ElementTree(robot).write(file)
            model,plant = TrajectoryFK(file),NativeChunk(file)
        current = np.asarray([.2,-.3,.8,.12,-.3,1.],dtype=np.float32)
        p,r = plant.arm.pose(current)
        q = torch.from_numpy(current[None,:])
        got,attitude = model(q)
        np.testing.assert_allclose(got.detach().numpy()[0],p,atol=1.e-6)
        np.testing.assert_allclose(attitude.detach().numpy()[0],r.as_matrix(),atol=1.e-6)
        target = torch.zeros((1,16,7))
        target[0,:,:6] = .1
        output = (-target).clone().requires_grad_(True)
        value,_ = trajectory_loss(model,current[None],output,target)
        value.backward()
        self.assertGreater(value.item(),0.)
        self.assertTrue(torch.isfinite(output.grad).all())
        self.assertGreater(output.grad[0,:4,:6].abs().sum().item(),0.)


if __name__=="__main__":
    unittest.main()
