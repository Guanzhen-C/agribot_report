import math
import unittest

import numpy as np

from . import broad_wrist_cohort as cohort
from . import reprojected_wrist_value as value


CAMERA = [0.,0.,0.,0.,0.,0.,1.]


class NativeWristCohortTest(unittest.TestCase):
    def test_preregistered_strict_group_never_enters_calibration_or_training(self):
        trees = list(range(112))
        seen = set(trees[:99])
        rows = cohort.tree_groups(trees,seen)
        self.assertEqual(cohort.tree_groups(reversed(trees),seen),rows)
        self.assertEqual({t for _,audit,t in rows if audit=="strict"},set(trees)-seen)
        self.assertEqual(len(rows),len({t for _,_,t in rows}))
        self.assertTrue(all(t in seen for fold,_,t in rows if fold!="holdout"))
        self.assertEqual(sum(fold=="train" for fold,_,_ in rows),cohort.TRAIN)

    def test_nonsquare_projection_and_measured_click_agree(self):
        fov = 1.25
        focal = 160./math.tan(fov/2.)
        target = np.array([.42, .42*25/focal, .42*16/focal])
        rgb = np.zeros((240,320,3),dtype=np.uint8)
        depth = np.full((240,320),np.inf,dtype=np.float32)
        rgb[100:109,131:140] = [120,12,15]
        depth[100:109,131:140] = .39
        click, cue = cohort.visible_prompt(rgb,depth,CAMERA,fov,target)
        self.assertEqual(click,[270,208])
        self.assertLess(np.linalg.norm(cue-target),.005)
        self.assertIsNone(cohort.visible_prompt(rgb,np.full((240,320),.23),CAMERA,fov,target))

    def test_free_surface_and_unobserved_are_distinct(self):
        depth = np.full((240,320),.4)
        row = np.array([[[.1,0.,0.],[.4,0.,0.],[.8,0.,0.],[.2,0.,1.]]])
        free, surface = value.ray_states(row,depth,CAMERA,1.25)
        self.assertEqual(free.tolist(),[[True,False,False,False]])
        self.assertEqual(surface.tolist(),[[False,True,False,False]])

    def test_projection_preserves_common_detection_and_matches_model_width(self):
        pooled = np.linspace(0,1,160,dtype=np.float32)
        cue, up = [.38,0.,.03], np.array([0.,0.,1.])
        eyes = [np.array([.2,-.06+i*.024,.06]) for i in range(6)]
        x = value.replace_visual(pooled,np.full((240,320),np.inf),CAMERA,1.25,cue,up,eyes)
        np.testing.assert_array_equal(x[:16],pooled[:16])
        self.assertEqual(x.shape,(160,))
        self.assertEqual(x.reshape(-1)[18],1.)
        self.assertEqual(x.reshape(-1)[16],0.)

    def test_an_acquisition_failure_stays_in_the_denominator(self):
        roster = {"trials":[{"tree":1,"split":"holdout","audit_group":"strict"},
                            {"tree":2,"split":"holdout","audit_group":"strict"}]}
        keys, counts = value.group_index(roster,{"cases":[{"tree":1}],"skipped":[{"tree":2}]})
        self.assertEqual(keys,{1:"strict",2:"strict"})
        self.assertEqual(counts["strict"],2)
        with self.assertRaises(ValueError):
            value.group_index(roster,{"cases":[{"tree":1}],"skipped":[]})
        result = value.bootstrap_delta(
            {"chosen":{"rows":[{"tree":1,"strong_pair":True}]},"fixed":{"rows":[]}},
            [1,2],"chosen","fixed")
        self.assertAlmostEqual(result["delta_rate"],.5)


if __name__=="__main__":
    unittest.main()
