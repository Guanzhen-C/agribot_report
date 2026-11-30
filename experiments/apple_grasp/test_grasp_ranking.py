from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_ranking import choose, priority, travel


class GraspRankingTests(unittest.TestCase):
    def test_prefers_margin_then_shorter_motion(self):
        rows = [dict(index=0, margin_passes=1, joint_travel_rad=.1),
                dict(index=1, margin_passes=3, joint_travel_rad=.9),
                dict(index=2, margin_passes=3, joint_travel_rad=.7)]
        self.assertEqual([r["index"] for r in sorted(rows, key=priority)], [2, 1, 0])

    def test_counts_backtracking_as_motion(self):
        points = [SimpleNamespace(positions=p) for p in ([0., 0.], [1., -.5], [0., 0.])]
        self.assertEqual(travel(SimpleNamespace(points=points)), 3.)
        with self.assertRaisesRegex(RuntimeError, "finite joint trajectory"):
            travel(SimpleNamespace(points=points[:1]))

    def test_mobile_does_not_execute_unscreened_fallback(self):
        arm = Mock()
        arm.fresh_wrist.side_effect = TimeoutError("no fresh wrist view")
        baseline = lambda *_: [(np.zeros(3), np.array([1., 0., 0.]), Rotation.identity().as_quat())]
        events = []
        frames = list(choose(arm, None, None, baseline, Path("."), events.append, 1, screened_only=True))
        self.assertFalse(frames)
        arm.execute.assert_called_once()
        self.assertEqual(events[-1]["event"], "no_execution")

    def test_mobile_exposes_only_the_first_ranked_angle(self):
        from experiments.orbot_baseline import run as robot

        arm = Mock()
        arm.forecast_transfer = None
        arm.fresh_wrist.return_value = (np.zeros((3, 3, 3), dtype=np.uint8), np.ones((3, 3)), 5)
        point, up = np.array([.4, .1, .3]), np.array([0., 0., 1.])
        arm.plant.pose.return_value = (point, Rotation.identity())
        arm.strict_cartesian.return_value = SimpleNamespace(points=[SimpleNamespace(positions=[0.] * 6)])
        fruit = SimpleNamespace(center=point)
        q = Rotation.identity().as_quat()
        baseline = lambda *_: [(point, d, q) for d in np.eye(3)[:2]]
        events = []
        with (patch.object(robot, "tool_pose", return_value=(np.zeros(3), Rotation.identity())),
              patch.object(robot, "apples", return_value=[]),
              patch.object(robot, "stem", return_value=(point, up, 30)),
              patch("grasp_ranking.endpoint"), patch("grasp_ranking.travel", return_value=1.),
              patch("grasp_ranking.np.savez_compressed")):
            frames = list(choose(arm, fruit, up, baseline, Path("."), events.append, 1, screened_only=True))
        self.assertEqual(len([row for row in events if row["event"] == "candidate"]), 2)
        self.assertEqual(len(frames), 1)
        arm.execute.assert_called_once()  # Only the wrist survey moves the arm here.


if __name__ == "__main__":
    unittest.main()
