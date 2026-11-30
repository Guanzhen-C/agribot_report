from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import grounded_native_joint_wire as ipc
from .grounded_native_joint_actor import GroundedNativeJointVLA


class GroundedNativeJointTest(unittest.TestCase):
    def test_image_only_features_change_one_token_and_the_hook_is_removed(self):
        model = GroundedNativeJointVLA.__new__(GroundedNativeJointVLA)
        projection = nn.Identity()
        model.policy = SimpleNamespace(model=SimpleNamespace(state_proj=projection))
        model.actor = SimpleNamespace(device="cpu")
        model.image_only = SimpleNamespace(
            map=lambda x,eye: x.mean(dim=(1,2,3)),
            readout=lambda s:s[:,None].repeat(1,5))
        model.adapter = nn.Linear(5,4,bias=False)
        nn.init.constant_(model.adapter.weight,.25)
        frames = np.zeros((2,2,3,256,256),dtype=np.uint8)
        frames[0,1] = 255
        state = torch.zeros(2,4)
        with model.condition(frames):
            result = projection(state)
            self.assertTrue(torch.all(result[0]>0))
            self.assertTrue(torch.all(result[1]<0))
        self.assertTrue(torch.equal(projection(state),state))
        with model.condition(frames,enabled=False):
            self.assertTrue(torch.equal(projection(state),state))

    def test_worker_uses_the_existing_certificate_transport_without_recursion(self):
        original_name = ipc.stock.__name__

        @contextmanager
        def fake(*args):
            self.assertEqual(ipc.stock.__name__,ipc.__name__)
            yield "exact native transport"

        with patch.object(ipc,"NATIVE_CONNECT",fake),patch.object(ipc.stock,"connect",ipc.connect):
            with ipc.connect(None,None,None,None,None) as child:
                self.assertEqual(child,"exact native transport")
        self.assertEqual(ipc.stock.__name__,original_name)


if __name__=="__main__":
    unittest.main()
