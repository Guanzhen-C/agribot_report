from dataclasses import replace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA, TCP, wrist_orientation_in_shell
from .active_views import FEATURE_DIM
from .fruit_target import LITE6_SHOULDER
from .wrist_view_geometry import corroborates, depth_cue, gaze, qualified
from .wrist_view_q import Episode, features, result, replay, transitions


class WristViewTest(unittest.TestCase):
    def test_pointing_uses_measured_depth_and_refuses_an_incoherent_surface(self):
        camera = [0.,0.,0.,0.,0.,0.,1.]
        depth = np.full((480,640),.31)
        np.testing.assert_allclose(depth_cue(depth,camera,1.25,(320,240)),[.342,0.,0.])
        depth[238:240,318:323] = .20
        with self.assertRaisesRegex(ValueError,"coherent"):
            depth_cue(depth,camera,1.25,(320,240))
        with self.assertRaisesRegex(ValueError,"border"):
            depth_cue(depth,camera,1.25,(639,240))

    def test_tcp_to_camera_reprojects_the_same_point(self):
        cue = np.array([.50,-.33,.59])
        for pan in (-35.,0.,35.):
            for roll in (-35.,0.,35.):
                tcp,q = gaze(cue,np.asarray(LITE6_SHOULDER),(pan,.06),roll)
                shell = Rotation.from_quat(q)
                eye = tcp+shell.apply(CAMERA-TCP)
                camera = shell*wrist_orientation_in_shell()
                p = camera.inv().apply(cue-eye)
                self.assertGreater(p[0],.2)
                np.testing.assert_allclose(p[1:],0.,atol=1.e-8)

    def test_wrist_pair_rejects_ambiguous_or_stale_target(self):
        cue = [0.,.2,.54]
        candidate = dict(coarse_reach=True,center_in_base=cue,confidence=.8)
        self.assertEqual(qualified([candidate],cue),candidate)
        self.assertIsNone(qualified([candidate,candidate],cue))
        before = dict(target=candidate,stamp_ns=21,camera=[0.,0.,0.])
        other = dict(target=candidate,stamp_ns=22,camera=[0.,0.,.12])
        self.assertTrue(corroborates(before,other))
        self.assertFalse(corroborates(before,other|dict(stamp_ns=21)))
        self.assertFalse(corroborates(before,other|dict(camera=[0.,0.,.025])))

    def test_q_features_cannot_infer_the_evaluator_identity(self):
        image = np.zeros(FEATURE_DIM,dtype=np.float32)
        cue = [.50,-.33,.59]
        cameras = [[i*.09,0.,0.] for i in range(6)]
        views = {i:dict(target=dict(center_in_base=cue,confidence=.9),camera=cameras[i],features=image) for i in range(6)}
        e = Episode(10,cue,False,image,cameras,views,cue)
        wrong = replace(e,target=[.80,-.1,.55])
        np.testing.assert_array_equal(features(e,(0,),1,True),features(wrong,(0,),1,True))
        self.assertEqual(result(e,(0,1)),"correct")
        self.assertEqual(result(wrong,(0,1)),"wrong")
        counterfactual = transitions([wrong])
        self.assertTrue(all(r[-2]<-1. for r in counterfactual[2]))
        self.assertEqual(replay(lambda e,h,ls:ls[0],[e])["rows"][0]["action_order"],(0,1))


if __name__=="__main__":
    unittest.main()
