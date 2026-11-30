import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tray_transfer import joint_lift


class TrayTransferTests(unittest.TestCase):
    def test_collects_continuous_checkpoints(self):
        class Plant:
            def pose(self, joints):
                return np.zeros(3), Rotation.from_rotvec([0., joints[0], 0.])

        end = np.array([.38, 0., 0., 0., 0., 0.])
        score, knots = joint_lift(Plant(), np.zeros(6), end, Rotation.identity(), .85, .42)
        np.testing.assert_allclose(knots[:, 0], [.095, .19, .285, .38])
        np.testing.assert_allclose(score, [.38, .38])

    def test_joint_wind_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "wind"):
            joint_lift(None, np.zeros(6), np.full(6, 3.2), Rotation.identity(), .85, .42)

    def test_wrist_tilt_rejected(self):
        class Plant:
            def pose(self, joints):
                return np.zeros(3), Rotation.from_rotvec([0., joints[0], 0.])

        with self.assertRaisesRegex(RuntimeError, "rotate"):
            joint_lift(Plant(), np.zeros(6), np.full(6, .5), Rotation.identity(), .85, .42)


if __name__ == "__main__":
    unittest.main()
