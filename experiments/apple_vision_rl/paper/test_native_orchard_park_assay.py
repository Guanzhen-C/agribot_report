"""Check the stationary-pose and observation witness contracts."""

import math
import unittest

from scipy.spatial.transform import Rotation

from .native_orchard_park_assay import base_delta, image_matches_station, reach_proxy, shifted


POSE = [2.,3.,.1,0.,0.,0.,1.]


class ParkAssayTest(unittest.TestCase):
    def test_arrival_yaw_wrap_and_worst_case_distance(self):
        target = [2.,3.,math.pi]
        q = Rotation.from_euler("z",-math.pi+.08).as_quat()
        delta = base_delta(target, [2.01,3.02,.04,*q])
        self.assertAlmostEqual(delta[2], .08)
        park = [0.,0.,0.]
        offset = [0.,.6,0.]
        self.assertEqual(shifted(park,offset),[0.,.6,0.])
        self.assertAlmostEqual(reach_proxy(park,offset,[1.,0.,.1],[.2,0.,.1],0.),1.)

    def test_use_frame_and_clock_only_in_simulation_time(self):
        correct = dict(before_sim_ns=200,frame_sim_ns=350,after_sim_ns=400,
                       observer_wall_sec=[1795340000.,1795340000.2])
        self.assertTrue(image_matches_station(correct,POSE,POSE))
        self.assertFalse(image_matches_station(correct|dict(frame_sim_ns=200),POSE,POSE))
        self.assertFalse(image_matches_station(correct|dict(frame_sim_ns=401),POSE,POSE))
        self.assertFalse(image_matches_station(correct,POSE,[2.006,*POSE[1:]]))
        q = Rotation.from_euler("z",.02).as_quat()
        self.assertFalse(image_matches_station(correct,POSE,[*POSE[:3],*q]))
