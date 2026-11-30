import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .parking_counterfactual import fallback_decision, resulting_plan, transport


class ParkingCounterfactualTest(unittest.TestCase):
    def test_transport_preserves_world_points_and_measured_camera_rays(self):
        ra, rb = Rotation.from_euler("xyz", [.02, -.05, -.46]), Rotation.from_euler("xyz", [-.03, .01, .15])
        a, b = np.array([6.5, 9., .10]), np.array([6.25, 8.95, .08])
        center = np.array([.45, .18, .62])
        cloud = np.array([[.3, 0., .25], [.5, .1, .7]])
        view_origin = np.array([.13, -.2, .7])
        camera = Rotation.from_euler("xyz", [.12, .4, -.15])
        dest_center, dest_cloud, dest_view, up = transport(
            (center, cloud, np.r_[view_origin, camera.as_quat()]), np.r_[a, ra.as_quat()], np.r_[b, rb.as_quat()])
        np.testing.assert_allclose(rb.apply(dest_center)+b, ra.apply(center)+a)
        np.testing.assert_allclose(rb.apply(dest_cloud)+b, ra.apply(cloud)+a)
        np.testing.assert_allclose(rb.apply(dest_view[:3])+b, ra.apply(view_origin)+a)
        ray = np.array([1., .16, -.22])
        np.testing.assert_allclose((rb*Rotation.from_quat(dest_view[3:])).apply(ray), (ra*camera).apply(ray))
        np.testing.assert_allclose(rb.apply(up), [0, 0, 1.], atol=1.e-12)

    def test_only_a_whole_chain_counts_and_checks_stop_when_found(self):
        row = dict(candidates=[dict(labels=[1, 0, None, None]), dict(labels=[1, 1, 1, 1]), dict(labels=[0, None, None, None])])
        self.assertEqual(resulting_plan(row, [0, 1, 2], 1), dict(complete=False, candidates_checked=1))
        self.assertEqual(resulting_plan(row, [0, 1, 2], 3), dict(complete=True, candidates_checked=2))

    def test_retry_does_not_move_if_current_plan_succeeded(self):
        current = dict(id="a", complete=True, candidates_checked=1)
        output = fallback_decision(current, [], {}, 2)
        self.assertTrue(all(result["complete"] and not result["moved"] and result["candidates_checked"] == 1
                            for result in output.values()))

    def test_retry_equal_angle_budget(self):
        current = dict(id="a", complete=False, candidates_checked=2, angular_order=list(range(5)))
        chosen = dict(id="b", complete=True, reach_m=.31, displacement_m=.14, max_score=.82, candidates_checked=1)
        row = dict(candidates=[dict(labels=[0, None, None, None])]*4+[dict(labels=[1, 1, 1, 1])])
        output = fallback_decision(current, [chosen], {"a": row}, 2)
        self.assertEqual(output["stay_retry"], dict(complete=False, candidates_checked=4, moved=False))
        self.assertTrue(output["transport_retry"]["complete"])
        self.assertEqual(output["transport_retry"]["candidates_checked"], 3)


if __name__ == "__main__":
    unittest.main()
