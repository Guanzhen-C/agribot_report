import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .anchored_reach import anchor_vector, transport_angle
from .park_reach_search import Wood, model_pose, park_residual
from .park_view import orient_private_camera
from .stem_band import permitted_height


class Plane:
    def height(self, point):
        return .035*point[0]-.024*point[1]


class ReachEnvelopeTest(unittest.TestCase):
    def test_direction_is_invariant_across_body_tilt_and_azimuth_wrap(self):
        bases = ([1., 2., .6, *Rotation.from_euler("xyz", [0., 0., 3.13]).as_quat()],
                 [1.12, 2.03, .58, *Rotation.from_euler("xyz", [-.07, .03, -3.11]).as_quat()])
        stem_world, grasp_world = [0.02, .05, 1.], np.array([.7, 1.6, 1.1])
        shoulder = [.25, 0., .40]
        relative = []
        for b in bases:
            approx = Rotation.from_quat(b[3:]).inv()
            relative.append((approx.apply(grasp_world-b[:3]), shoulder, approx.apply(stem_world)))
        vec = anchor_vector(bases[0], *relative[0], .6, -.2)
        after = transport_angle(vec, bases[1], *relative[1])
        np.testing.assert_allclose(anchor_vector(bases[1], *relative[1], *after), vec, atol=1e-10)
        self.assertNotAlmostEqual(after[0], .6, places=4)

    def test_residual_world_reconstruction_preserves_pose(self):
        wheels = np.array([[.53, .30], [.53, -.30], [0., .30], [0., -.30]])
        around = [.5, -.2, math.pi-.03]
        measured = [.503, -.209, .16, *Rotation.from_euler("xyz", [-.02, .04, -math.pi+.01]).as_quat()]
        error = park_residual(Plane(), wheels, .126, around, measured)
        rebuilt = model_pose(Plane(), wheels, .126, around, error)
        np.testing.assert_allclose(rebuilt[:3], measured[:3], atol=1e-12)
        self.assertAlmostEqual(abs(np.dot(rebuilt[3:], measured[3:])), 1., places=12)

    def test_wood_subset_compacts_and_types_moveit_triangle_indices(self):
        scene = Wood(dict(vertices_in_world=[[5, 5, .5], [5, 5, .7], [5, 5.2, .5],
                                             [0, 0, .5], [.1, 0, .5], [0, .1, .7]],
                          triangles=[[0, 1, 2], [3, 5, 4]]))
        verts, faces = scene.near([0., 0., 0.])
        self.assertEqual(faces.dtype, np.uint32)
        self.assertEqual(faces.tolist(), [[0, 2, 1]])
        self.assertEqual(len(verts), 3)

    def test_grasp_shift_cannot_extend_or_leave_the_native_stem(self):
        self.assertTrue(permitted_height(.04, -.005))
        self.assertTrue(permitted_height(.04, .005))
        self.assertFalse(permitted_height(.034, .005))
        with self.assertRaises(ValueError):
            permitted_height(.040, .012)

    @staticmethod
    def camera():
        root = ET.fromstring("""<model><link name="base_link"><sensor name="apple_task_overview">
                        <pose>0.06 0.18 0.88 0 0.52 -0.28</pose></sensor></link></model>""")
        return root, dict(task_overview_pose=(.06, .18, .88, 0., .52, -.28))

    def test_camera_yaw_calibration_and_mount_match(self):
        model, manifest = self.camera()
        orient_private_camera(model, manifest, -1.05)
        mounted = list(map(float, model.findtext("link/sensor/pose").split()))
        self.assertEqual(manifest["task_overview_pose"], mounted)
        self.assertEqual(mounted[-1], -1.05)
        self.assertEqual(manifest["research_camera_ablation"]["original_pose"][-1], -.28)

    def test_camera_patch_rejects_existing_calibration_mismatch(self):
        model, manifest = self.camera()
        manifest["task_overview_pose"] = (.06, .18, .88, 0., .52, -.14)
        with self.assertRaises(ValueError):
            orient_private_camera(model, manifest, -1.05)


if __name__ == "__main__":
    unittest.main()
