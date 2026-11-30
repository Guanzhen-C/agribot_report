import math
import unittest

from .grip_pose_offsets import SHIFTS, offsets


class Grid:
    def __init__(self, accepted):
        self.accepted = accepted
        self.poses = []

    def covers_footprint(self, pose, hull):
        self.poses.append(pose)
        return len(self.poses)-1 == self.accepted


class GripPoseOffsetsTest(unittest.TestCase):
    def test_offset_uses_body_coordinates_and_first_clear_footprint(self):
        grid = Grid(1)
        i, p = offsets([1., 2., math.pi/2], grid, [])
        self.assertEqual(i, 1)
        self.assertAlmostEqual(grid.poses[0][1], 2.1)
        self.assertAlmostEqual(p[0], 1.)
        self.assertAlmostEqual(p[1], 1.9)
        self.assertEqual(len(grid.poses), 2)

    def test_no_eligible_perturbation_is_not_a_disguised_repeat(self):
        grid = Grid(None)
        nominal = [4., 5., .1]
        i, p = offsets(nominal, grid, [])
        self.assertIsNone(i)
        self.assertEqual(p, nominal)
        self.assertEqual(len(grid.poses), len(SHIFTS))
