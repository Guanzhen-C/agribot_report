import unittest

import numpy as np
import torch
from torch import nn

from .build_wrist_aperture_views import aperture,variants
from .continuous_rgb_targets import sized_rgb
from .fit_wrist_aperture_readiness import measures
from .wrist_conditioned_native_actor import as_optical,learned_jaw


class WristContextTest(unittest.TestCase):
    def test_live_wrist_is_the_same_stock_optical_frame_and_does_not_use_panorama(self):
        camera=np.random.default_rng(934).integers(0,256,(480,640,3),dtype=np.uint8)
        label=variants(camera)
        raster=sized_rgb(camera)
        picture=np.stack((raster,raster[::-1]))[None,:]
        np.testing.assert_array_equal(as_optical(picture)[0],label[0])
        self.assertEqual(aperture(),(208,249,432,473))

    def test_learned_only_jaw_flow_channel_changes_and_gradients_reach_the_adapter(self):
        value=torch.randn(2,16,10,requires_grad=True)
        features=torch.randn(2,41,requires_grad=True)
        adapter=nn.Linear(42,1)
        conditioned=learned_jaw(value,features,adapter)
        torch.testing.assert_close(conditioned[...,:6],value[...,:6],atol=0.,rtol=0.)
        torch.testing.assert_close(conditioned[...,7:],value[...,7:],atol=0.,rtol=0.)
        self.assertLessEqual(float((conditioned[...,6]-value[...,6]).detach().abs().max()),.450001)
        conditioned[...,6].sum().backward()
        self.assertGreater(adapter.weight.grad.abs().sum().item(),0.)

    def test_rank_score_counts_within_tree_contrasts(self):
        values=np.array([2.,3.,5.,7.])
        y=np.array([0,1,0,1])
        tree=np.array([1,1,2,2])
        self.assertEqual(measures(values,y,tree,4.)["tree_mean_pair_order"],1.)
        self.assertEqual(measures(values,y,tree,4.)["tree_mean_balanced_accuracy"],.5)
