import unittest

import numpy as np
import torch

from .build_native_stem_progress import advance
from .continuous_chunk import MAX_GAP_M
from .probe_held_native_stem_progress import CONDITIONS, control_views, summarize
from .train_native_stem_progress import progress_loss


class NativeStemProgressTest(unittest.TestCase):
    @staticmethod
    def pose(x, gap=MAX_GAP_M):
        return np.array([x,0.,0.,0.,0.,0.,1.,gap])

    def test_only_real_open_motion_toward_stem(self):
        stem = np.zeros(3)
        self.assertEqual(advance(self.pose(.150),self.pose(.141),stem)[0],"outer")
        self.assertEqual(advance(self.pose(.075),self.pose(.060),stem)[0],"inner")
        for end in (self.pose(.159),self.pose(.149),self.pose(.141,gap=.004)):
            self.assertIsNone(advance(self.pose(.150),end,stem))

    def test_gradients_penalize_stopping_going_back_and_cross_track(self):
        start = torch.tensor([[.150,0.,0.]])
        end = torch.tensor([[.138,0.,0.]])
        mirror = torch.tensor([[.162,0.,0.]],requires_grad=True)
        exact,ratio = progress_loss(start,end,start,end)
        stopped,_ = progress_loss(start,end,start,start)
        lateral,_ = progress_loss(start,end,start,torch.tensor([[.138,.012,0.]]))
        wrong,_ = progress_loss(start,end,start,mirror)
        self.assertEqual(float(exact),0.)
        self.assertEqual(float(ratio[0]),1.)
        self.assertGreater(float(lateral),float(exact))
        self.assertGreater(float(wrong.detach()),float(stopped))
        wrong.backward()
        self.assertGreater(float(mirror.grad[0,0]),0.)

    def test_paired_controls_touch_only_intended_image(self):
        sensor = np.zeros((1,2,3,256,256),dtype=np.uint8)
        sensor[:,0,:,32:224,::2] = 240
        sensor[:,1,:,:,::2] = 220
        wrist = control_views(sensor,CONDITIONS[1])
        pano = control_views(sensor,CONDITIONS[2])
        self.assertFalse(np.array_equal(wrist[:,0],sensor[:,0]))
        self.assertFalse(np.array_equal(pano[:,1],sensor[:,1]))
        np.testing.assert_array_equal(wrist[:,1],sensor[:,1])
        np.testing.assert_array_equal(pano[:,0],sensor[:,0])
        np.testing.assert_array_equal(wrist[:,0,:,:32],sensor[:,0,:,:32])

    def test_paired_gain_and_mechanical_prefix_are_separate(self):
        rows = [dict(condition=c,frame=i,seed=1,raw_gain_mm=g,
                     checked_segments=n,mechanical_gain_mm=g)
                for i,base in enumerate((5.,9.)) for c,g,n in (
                    (CONDITIONS[0],base,4),(CONDITIONS[1],base-2.,0),(CONDITIONS[2],base-3.,3))]
        result = summarize(rows)
        self.assertEqual(result["authentic"]["positive_complete"],2)
        self.assertEqual(result[CONDITIONS[1]]["authentic_minus_control_gain_mm"],2.)
        self.assertEqual(result[CONDITIONS[2]]["authentic_minus_control_gain_mm"],3.)
        self.assertIsNone(result[CONDITIONS[2]]["median_complete_gain_mm"])


if __name__ == "__main__":
    unittest.main()
