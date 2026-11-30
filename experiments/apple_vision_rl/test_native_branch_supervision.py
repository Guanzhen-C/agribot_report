import math
import unittest

import numpy as np
import torch

from .build_panorama_visible_contacts import local_pixel
from .orchard_overview_panorama import MOUNT
from .train_native_branch_preference import branch_loss


class BranchSupervisionTest(unittest.TestCase):
    def test_preference_pushes_away_from_the_measured_rejected_direction(self):
        demonstration = torch.zeros((16,7))
        branch = demonstration.clone()
        branch[:2,1] = .5
        chosen = branch.clone().requires_grad_(True)
        bad = branch_loss(chosen,demonstration,branch,2)
        self.assertGreater(bad.item(),.5)
        bad.backward()
        self.assertGreater(chosen.grad[0,1].item(),0.)
        self.assertEqual(chosen.grad[2:].abs().sum().item(),0.)
        self.assertEqual(branch_loss(demonstration,demonstration,branch,2).item(),0.)

    def test_archived_panoramic_label_uses_the_pixels_camera_axes(self):
        identity = [0.,0.,0.,0.,0.,0.,1.]
        yaw = MOUNT[-1]
        straight = np.asarray(MOUNT[:3])+[math.cos(yaw),math.sin(yaw),0.]
        center = local_pixel(straight,identity,identity)
        self.assertAlmostEqual(center[0],127.5)
        left = np.asarray(MOUNT[:3])+[math.cos(yaw+.5),math.sin(yaw+.5),0.]
        right = np.asarray(MOUNT[:3])+[math.cos(yaw-.5),math.sin(yaw-.5),0.]
        self.assertLess(local_pixel(left,identity,identity)[0],center[0])
        self.assertGreater(local_pixel(right,identity,identity)[0],center[0])


if __name__=="__main__":
    unittest.main()
