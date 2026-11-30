"""An approach hint must not move a mandatory waypoint or authorize an obstructed approach."""

from types import SimpleNamespace
import unittest

from .full_orchard_aligned_plan import add_lead_in, terminal_alignment
from .full_orchard_collect import check_lead_in


def grid(clear=lambda _: True):
    return SimpleNamespace(covers_footprint=lambda pose, _: clear(pose), config={"resolution": .05})


class FullOrchardAlignedPlanTest(unittest.TestCase):
    def test_add_lead_in_before_the_original_park_and_after_mandatory_waypoints(self):
        desired = [10., 28.5, 0.]
        initial = [[4., 32., 3.14], [4., 29., 0.]]
        leg = dict(passes=[3, 4], goals=[*initial, desired], harvest=dict(pose=desired, sites=["background_268"]))
        changed = add_lead_in(leg, 1.6, grid(), [])
        self.assertEqual(changed["passes"], [3, 4])
        self.assertEqual(changed["goals"], [*initial, [8.4, 28.5, 0.], desired])
        self.assertEqual(changed["harvest"]["pose"], desired)
        self.assertEqual(leg["goals"], [*initial, desired])

    def test_only_clear_straight_forward_lead_in_is_allowed(self):
        g = grid(lambda pose: not 8.9 < pose[0] < 9.1)
        goal = [10., 28.5, 0.]
        with self.assertRaisesRegex(ValueError, "does not clear"):
            check_lead_in([8.4, 28.5, 0.], goal, g, [])
        with self.assertRaisesRegex(ValueError, "straight, forward"):
            check_lead_in([11.6, 28.5, 0.], goal, grid(), [])
        with self.assertRaisesRegex(ValueError, "straight, forward"):
            check_lead_in([8.4, 28.5, .1], goal, grid(), [])

    def test_planned_tail_needs_footprint_and_alignment(self):
        goal = [3., 0., 0.]
        straight = [[1., 0., 0.], [2., 0., 0.], goal]
        self.assertTrue(terminal_alignment(straight, goal, grid(), [])["accepted"])
        self.assertFalse(terminal_alignment([[1., 0., 0.], [2., .18, .2], goal], goal, grid(), [])["accepted"])
        self.assertFalse(terminal_alignment(straight, goal, grid(lambda p: not 2.4 < p[0] < 2.6), [])["accepted"])
