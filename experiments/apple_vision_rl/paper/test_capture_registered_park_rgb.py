"""Measured station and projection gates for unactuated optic recordings."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .. import orchard_overview_panorama as optics
from .capture_registered_park_rgb import admit_station, close_pose, panorama_pixel


def pose(x=0., y=0., yaw=0.):
    return [x,y,0.,*Rotation.from_euler("z",yaw).as_quat()]


class ParkObservationTests(unittest.TestCase):
    def test_motion_evidence_requires_translation_yaw_and_requested_pose(self):
        nominal = pose()
        requested = [.085,.025,.10]
        self.assertTrue(admit_station(pose(.088,.022,.104),nominal,requested))
        self.assertFalse(admit_station(nominal,nominal,requested))
        self.assertFalse(admit_station(pose(.085,.025,.004),nominal,requested))
        self.assertFalse(admit_station(pose(-.085,.025,.10),nominal,requested))

    def test_stability_measures_whole_pose_with_quaternion_sign_equivalence(self):
        anchor = pose(yaw=.04)
        same = anchor[:3]+[-x for x in anchor[3:]]
        self.assertTrue(close_pose(anchor,same,.002,.015))
        self.assertFalse(close_pose(anchor,pose(.003,yaw=.04),.002,.015))
        self.assertFalse(close_pose(anchor,pose(yaw=.06),.002,.015))

    def test_projection_uses_measured_shift_and_rejects_synthetic_zero_parallax(self):
        mount = np.array(optics.MOUNT[:3])
        azimuth = optics.MOUNT[-1]
        grip = mount + [.3*np.cos(azimuth),.3*np.sin(azimuth),0.]
        same = panorama_pixel(grip,pose(),pose())
        rotated = panorama_pixel(grip,pose(),pose(.085,.025,.100))
        self.assertAlmostEqual(same[0],127.5)
        self.assertNotAlmostEqual(same[0],rotated[0],places=2)


if __name__=="__main__":
    unittest.main()
