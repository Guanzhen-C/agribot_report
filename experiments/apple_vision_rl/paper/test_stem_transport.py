import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .stem_axis_mobile_result import tray_contact
from .stem_transport import frame_transform, line_at, persistent, visible_axis


Q = [0.,0.,0.,1.]
BASE = [12.,13.,.043,*Q]


def observation(axis,tcp,t):
    return dict(axis=np.asarray(axis).tolist(),tcp=tcp,base=BASE,stamp=t)


def end_view():
    tcp = [0.,.004,.075,*Q]
    x = np.linspace(-.021,-.014,30)
    xyz = np.column_stack((x,-.003+.12*x,.071+.10*x))[None]
    return dict(tcp=tcp,base=BASE,stamp=4_000_000_000,prob=np.ones(xyz.shape[:2]),xyz=xyz,
                roi=np.ones(xyz.shape[:2],dtype=bool),cutoff=.55)


class TransportTests(unittest.TestCase):
    def test_frame_transform_inverts_with_mounted_and_base_rotations(self):
        p = [.41,.35,.63,*Rotation.from_euler("xyz",[-.2,.1,.6]).as_quat()]
        q = [.37,.33,.62,*Rotation.from_euler("xyz",[-.23,.04,.52]).as_quat()]
        a = [14.,18.,.1,*Rotation.from_euler("z",1.2).as_quat()]
        b = [14.01,18.005,.09,*Rotation.from_euler("xyz",[.03,.12,1.208]).as_quat()]
        points = np.random.default_rng(2).uniform(-.03,.10,(12,6,3))
        shifted = frame_transform(points,p,a,q,b)
        np.testing.assert_allclose(frame_transform(shifted,q,b,p,a),points,atol=1.e-13)

    def test_two_transported_axes_find_negative_residual_after_positive_jaw_motion(self):
        early = [0.,0.,0.,*Q]
        middle = [0.,-.002,.026,*Q]
        x = np.array([-.020,.020])
        line = np.column_stack((x,.001+.12*x,.146+.10*x))
        transferred = frame_transform(line,early,BASE,middle,BASE)
        now = end_view()
        a,b = (observation(line,early,1_000_000_000),
               observation(transferred,middle,2_000_000_000))
        fused = persistent([a,b],now)
        self.assertTrue(fused["valid"])
        self.assertAlmostEqual(fused["offset_m"],-.003)
        self.assertEqual(fused["fragment"]["inliers"],30)
        self.assertAlmostEqual(line_at(line,0.)[1],.001)
        now["xyz"][...,1] += .008
        self.assertFalse(persistent([a,b],now)["valid"])

    def test_disagreed_stem_stale_frame_or_mobile_base_cannot_trigger_correction(self):
        early = [0.,0.,0.,*Q]
        middle = [0.,-.002,.026,*Q]
        source = np.array([[-.02,-.0014,.144],[.02,.0034,.148]])
        a = observation(source,early,1_000_000_000)
        b = observation(frame_transform(source,early,BASE,middle,BASE)+[0.,.005,0.],middle,2_000_000_000)
        now = end_view()
        self.assertFalse(persistent([a,b],now)["valid"])
        self.assertFalse(persistent([a],now)["valid"])
        self.assertFalse(persistent([a|dict(stamp=-19_000_000_000)],now,consensus=False)["valid"])
        moved = list(BASE)
        moved[1] += .015
        self.assertFalse(persistent([a],now|dict(base=moved),consensus=False)["valid"])

    def test_robust_fit_requires_long_support_in_the_early_view(self):
        x = np.repeat(np.linspace(-.019,.021,24),12)
        xyz = np.column_stack((x,.003-.21*x,.12+.14*x))[None]
        roi = np.ones(xyz.shape[:2],dtype=bool)
        prob = np.full(roi.shape,.94)
        a = visible_axis(prob,xyz,roi,.6)
        self.assertGreater(a["span_m"],.030)
        self.assertAlmostEqual(line_at(a["axis"],0.)[1],.003,places=7)
        self.assertIsNone(visible_axis(prob,xyz,roi&(x<-.013),.6))

    def test_only_released_selected_fruit_may_contact_the_tray(self):
        tray = "hil_ackermann::base_link::cargo_left_collision"
        fruit = "harvest_apple_9::fruit::fruit_body"
        release = ("harvest_apple_9",100)
        self.assertTrue(tray_contact((tray,fruit),200,release))
        self.assertFalse(tray_contact((tray,fruit),99,release))
        self.assertFalse(tray_contact((tray,"harvest_apple_8::fruit::fruit_body"),200,release))
        self.assertFalse(tray_contact(("hil_ackermann::base_link::wheel",fruit),200,release))
        self.assertFalse(tray_contact((tray,fruit),200,None))


if __name__=="__main__":
    unittest.main()
