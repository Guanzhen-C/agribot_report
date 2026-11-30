import unittest

import numpy as np

from .wood_visibility import WoodVisibility, camera_to_world, inspect_view


IDENTITY = [0.,0.,0.,0.,0.,0.,1.]


class WoodVisibilityTest(unittest.TestCase):
    @staticmethod
    def blocker(x):
        return [[x,-1.,-1.],[x,1.,0.],[x,-1.,1.]]

    def test_first_hit_uses_segment_and_either_triangle_orientation(self):
        a = self.blocker(.2)
        for triangle in (a,a[::-1]):
            result = WoodVisibility([triangle,self.blocker(1.)]).occluded(
                [0.,0.,0.],[[.6,0.,0.],[.1,0.,0.],[.6,4.,0.]])
            self.assertEqual(result.tolist(),[True,False,False])

    def test_rgbd_depth_distinguishes_front_wood_from_visible_apple(self):
        depth = np.full((48,64),.20)
        target = (.6,0.,0.)
        hidden = inspect_view(WoodVisibility([self.blocker(.2)]),IDENTITY,IDENTITY,target,
                              shape=depth.shape,depth=depth)
        self.assertEqual((hidden["in_view"],hidden["visible"],hidden["foreground"]),(25,0,25))
        depth.fill(.575)
        open_view = inspect_view(WoodVisibility([self.blocker(1.)]),IDENTITY,IDENTITY,target,
                                 shape=depth.shape,depth=depth)
        self.assertEqual((open_view["in_view"],open_view["visible"],open_view["foreground"]),(25,25,0))

    def test_nonfront_or_outside_view_cannot_pass_visibility(self):
        wood = WoodVisibility([self.blocker(1.)])
        for target in [(-.6,0.,0.),(.5,2.,0.),(.5,0.,-2.)]:
            evidence = inspect_view(wood,IDENTITY,IDENTITY,target)
            self.assertEqual(evidence["in_view"],0)
            self.assertEqual(evidence["visible"],0)

    def test_camera_is_composed_with_full_measured_base_rotation(self):
        q = np.sqrt(.5)
        eye,r = camera_to_world([1.,2.,3.,0.,0.,q,q],[1.,0.,0.,0.,0.,q,q])
        np.testing.assert_allclose(eye,[1.,3.,3.],atol=1.e-9)
        np.testing.assert_allclose(r.apply((1.,0.,0.)),[-1.,0.,0.],atol=1.e-9)


if __name__=="__main__":
    unittest.main()
