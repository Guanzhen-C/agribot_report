import math
import unittest
from unittest.mock import patch

import numpy as np

from .adaptive_stem_views import choose_pair
from .stem_counterfactual_views import FOV, HEIGHT, WIDTH, stem_mask


def anchor(index, x):
    return dict(tcp=[x,0.,0.,0.,0.,0.,1.],stamp=index,path=str(index),span_m=.022,residual_m=.0003)


class JointStemViewsTest(unittest.TestCase):
    def test_single_and_near_identical_camera_poses_cannot_authorize(self):
        self.assertFalse(choose_pair([anchor(1,0.),None],{})["valid"])
        self.assertFalse(choose_pair([anchor(1,0.),anchor(2,.010)],{})["valid"])
        self.assertFalse(choose_pair([anchor(1,0.),anchor(1,.030)],{})["valid"])

    @patch("experiments.apple_vision_rl.paper.adaptive_stem_views.persistent")
    def test_support_selects_best_consistent_pair_and_abstains_on_disagreement(self, replay):
        values = [anchor(1,0.),anchor(2,.020),anchor(3,.040)]

        def result(pair, terminal):
            k = pair[-1]["stamp"]
            return dict(valid=True,offset_m=terminal[k],fragment=dict(inliers=9*k+pair[0]["stamp"]))

        replay.side_effect = result
        best = choose_pair(values, {2:.0003,3:.0005})
        self.assertEqual(best["valid_pairs"],3)
        self.assertEqual(best["support_stamps_ns"],[2,3])
        self.assertFalse(choose_pair(values,{2:.0003,3:.003})["valid"])

    def test_real_depth_differences_must_land_on_original_stem_volume(self):
        camera = [0.,0.,0.,0.,0.,0.,1.]
        socket, branch = [.25,0.,-.02],[.25,0.,.02]
        grown = np.full((HEIGHT,WIDTH),np.inf)
        removed = grown.copy()
        f = WIDTH/2/math.tan(FOV/2.)
        r = np.arange(round(HEIGHT/2-f*.017/.25),round(HEIGHT/2+f*.017/.25))
        grown[r,WIDTH//2] = .25
        removed[r,WIDTH//2] = .30
        grown[r,10] = .20
        mask, summary = stem_mask(grown,removed,camera,socket,branch)
        self.assertTrue(summary["strong"])
        self.assertEqual(summary["pixels"],int(mask.sum()))
        self.assertFalse(mask[:,10].any())
        empty, summary = stem_mask(grown,grown,camera,socket,branch)
        self.assertFalse(empty.any())
        self.assertFalse(summary["strong"])


if __name__=="__main__":
    unittest.main()
