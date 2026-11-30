import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .stem_axis import (AxisMask, STRIPS_M, displacement, features, fit_visible, jaw_intercept,
                        soft_intercept, stem_in_shell, surface_labels)
from .stem_axis_benchmark import maps, pair_list


class StemAxisTest(unittest.TestCase):
    def test_label_is_invariant_to_world_frame_and_responds_to_measured_tcp(self):
        # The fruit grows along -shell x, and the centered gripper is at its mid-height.
        orient = Rotation.from_euler("y",-.5*np.pi).as_quat().tolist()
        neutral = [0.,.001,.080,0.,0.,0.,1.]
        rigid = [8.,-5.,2.,*Rotation.from_euler("z",.4).as_quat()]
        transform = Rotation.from_quat(rigid[3:])
        fruit_xyz = np.array([.020,.003,.08])
        world = (transform.apply(fruit_xyz)+rigid[:3]).tolist()
        world_q = (transform*Rotation.from_quat(orient)).as_quat().tolist()
        a = stem_in_shell(fruit_xyz.tolist()+orient,.04,neutral,[0.,0.,0.,0.,0.,0.,1.])
        b = stem_in_shell(world+world_q,.04,neutral,rigid)
        moved = list(neutral)
        moved[1] += .003
        after = stem_in_shell(world+world_q,.04,moved,rigid)
        np.testing.assert_allclose(a,b,atol=1.e-12)
        self.assertAlmostEqual(jaw_intercept(a),.002)
        self.assertAlmostEqual(jaw_intercept(after),-.001)

    def test_labels_only_depth_surfaces_inside_the_stem(self):
        solid = np.array([[-.02,0.,.07],[.02,0.,.07]])
        measured = np.array([[[-.01,.0014,.07],[-.01,0.,.063],[-.03,0.,.07],[-.01,0.,.07]]])
        visible = np.array([[True,True,True,False]])
        np.testing.assert_equal(surface_labels(measured,visible,solid),[[True,False,False,False]])

    def test_visible_fit_abstains_when_supported_by_only_two_slabs(self):
        x = np.repeat((STRIPS_M[:-1]+STRIPS_M[1:])/2.,10)
        xyz = np.stack([x, .15*x+.0035, np.full(len(x),.071)],axis=1)[None]
        roi = np.ones(xyz.shape[:2],dtype=bool)
        prob = np.full(roi.shape,.9)
        fit = fit_visible(prob,xyz,roi,.6)
        self.assertTrue(fit["valid"])
        self.assertAlmostEqual(fit["offset_m"],.0035)
        self.assertAlmostEqual(displacement(fit),.0028)
        prob[:,20:] = .1
        self.assertEqual(displacement(fit_visible(prob,xyz,roi,.6)),0.)
        self.assertEqual(displacement(dict(valid=True,offset_m=.011)),.005)

    def test_depth_ablation_does_not_access_rgb(self):
        rgb = np.zeros((480,640,3),dtype=np.uint8)
        depth = np.full((480,640),.09,dtype=np.float32)
        first,_,_ = features(rgb,depth)
        second,_,_ = features(rgb+100,depth)
        torch.set_num_threads(2)
        masks = maps([AxisMask().eval()],"depth_paired",[dict(x=first),dict(x=second)],"cpu")
        np.testing.assert_equal(masks[0],masks[1])

    def test_differentiable_fit_is_finite_on_invalid_depth(self):
        x = torch.zeros((2,9,4,4))
        probabilities = torch.full((2,4,4),.5,requires_grad=True)
        offset = soft_intercept(probabilities,x)
        offset.sum().backward()
        self.assertTrue(bool(torch.isfinite(probabilities.grad).all()))
        self.assertTrue(bool((offset==0.).all()))

    def test_paired_loss_cannot_pair_different_trees_or_stem_conditions(self):
        row = dict(is_live_view=True,stem_points=50,station="a",angle=9,offset=.002)
        inputs = [row,row|dict(offset=.005),row|dict(station="b"),row|dict(angle=-9),
                  row|dict(is_live_view=False,offset=-.003),row|dict(stem_points=0,offset=-.003)]
        self.assertEqual(pair_list(inputs),[(0,1)])


if __name__=="__main__":
    unittest.main()
