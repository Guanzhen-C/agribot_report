import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .build_verified_wrist_panorama_grounding import wrist_pixel
from .parked_scene import CAMERA, TCP, WRIST_FOV, wrist_orientation_in_shell
from .train_native_measured_camera_bearing import bearing, steering_loss


class NativeMeasuredBearingTests(unittest.TestCase):
    def test_tensor_bearing_reproduces_original_calibrated_camera(self):
        p = np.array([.35,-.20,.41])
        rot = Rotation.from_euler("xyz",[.24,-.43,1.22])
        optical = rot*wrist_orientation_in_shell()
        point = p+rot.apply(CAMERA-TCP)+optical.apply([.23,.05,-.03])
        t = lambda values:torch.tensor(values,dtype=torch.float64)
        ray = bearing(t(p),t(rot.as_matrix()),t(point)).numpy()
        pixel = 127.5-(128./np.tan(.5*WRIST_FOV))*ray[1:]/ray[0]
        self.assertTrue(np.allclose(pixel,wrist_pixel(np.r_[p,rot.as_quat(),.0178],point)))

    def test_progress_loss_penalizes_turning_out_of_view(self):
        start = torch.nn.functional.normalize(torch.tensor([[1., .80, .10]]),dim=-1)
        seen = torch.nn.functional.normalize(torch.tensor([[1., .30, .10]]),dim=-1)
        missed = start.clone().requires_grad_()
        positive,_ = steering_loss(start,seen,seen)
        wrong,parts = steering_loss(start,seen,missed)
        self.assertAlmostEqual(float(positive),0.)
        self.assertGreater(float(wrong.detach()),0.)
        self.assertGreater(float(parts[-1].detach()),0.)
        wrong.backward()
        self.assertGreater(float(missed.grad[0,1]),0.)
