from contextlib import contextmanager
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from . import continuous_joint_policy_wire as stock, continuous_wrist_contact_wire as optical
from .continuous_joint_observation import TCP_AND_JOINTS
from .continuous_wrist_contact_actor import WEIGHT, image_delta


class WristFeatureTests(unittest.TestCase):
    def test_adapter_is_identity_at_zero_and_bounded_when_active(self):
        x = torch.tensor([[[.4,.6,.8]], [[3.,2.,1.]]])
        self.assertTrue(torch.equal(x,image_delta(x,torch.zeros((2,3)))))
        values = torch.tensor([[2.,8.,-3.], [2.,2.,8.]],requires_grad=True)
        result = image_delta(x, values)
        self.assertEqual(result.shape,x.shape)
        self.assertTrue((torch.abs(result-x)<=WEIGHT+1.e-6).all().item())
        result.sum().backward()
        self.assertGreater(values.grad.abs().sum().item(),0.)
        with self.assertRaises(ValueError):
            image_delta(x,torch.zeros((3,3)))

    def test_native_worker_router_uses_existing_transport(self):
        declared = stock.__name__
        calls = []

        @contextmanager
        def peer(checkpoint, log, digest, layout, mode):
            calls.append((stock.__name__,checkpoint,mode))
            yield "same wire"

        with patch.object(stock,"connect",peer):
            with optical.connect(Path("signed"),Path("log"),"digest",None,TCP_AND_JOINTS) as worker:
                self.assertEqual(worker,"same wire")
        self.assertEqual(calls,[(optical.__name__,Path("signed"),TCP_AND_JOINTS)])
        self.assertEqual(stock.__name__,declared)
        with self.assertRaisesRegex(ValueError,"Only sensor RGB"):
            stock.decode({"fruit_position":[1,2,3]})

    def test_contact_projection_rejects_the_visible_white_gripper(self):
        import numpy as np

        from .build_projected_contact_views import projected

        rgb = np.zeros((480,640,3),dtype=np.uint8)
        rgb[244:251,320:327] = (170,38,29)
        self.assertEqual(projected(np.array([.35,0.,0.]),1.2,rgb),[128.,128.])
        rgb[235:244,315:325] = 252
        self.assertIsNone(projected(np.array([.35,0.,0.]),1.2,rgb))
