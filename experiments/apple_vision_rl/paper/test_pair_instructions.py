from pathlib import Path
import tempfile
import unittest

import numpy as np

from .fruit_target import bind_pair, ordered_pair
from .pair_live import same_observation
from .visual_tracks import actual_coordinates, reassociate


def fruit(u, x, reachable=True):
    return dict(uv=[u, 100], center_in_base=[x, .25, .62], coarse_reach=reachable)


class OpticalPairTest(unittest.TestCase):
    def test_orders_the_optical_pair_without_using_identity_or_range_rank(self):
        left, right, far = fruit(42, .55), fruit(110, .34), fruit(7, .8, False)
        self.assertEqual(ordered_pair([right, far, left]), (left, right))

    def test_missing_extra_and_merged_apple_never_silently_change_the_pair(self):
        left, right = fruit(42, .55), fruit(110, .34)
        for choices in ([left], [left, right, fruit(129, .71)], [left, fruit(55, .34)], [left, fruit(110, .54)]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                ordered_pair(choices)

    def test_late_binding_verifies_both_and_cannot_bind_two_to_one(self):
        centers = {"a": [.35, .25, .62], "b": [.61, .25, .62]}
        self.assertEqual([name for name, _ in bind_pair((fruit(40, .60), fruit(100, .34)), centers)], ["b", "a"])
        with self.assertRaisesRegex(ValueError, "same physical fruit"):
            bind_pair((fruit(40, .34), fruit(100, .36)), centers)


class InstructionEvidenceTest(unittest.TestCase):
    def test_requires_byte_identical_sensor_and_state_input_apart_from_instruction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb = np.ones((3, 4, 4), np.uint8)
            q = np.array([.1, .2], np.float32)
            np.savez(root / "left.npz", views=rgb, state=q, instruction="left")
            np.savez(root / "right.npz", views=rgb, state=q, instruction="right")
            self.assertIsNotNone(same_observation(root, "left.npz", "right.npz"))
            np.savez(root / "right.npz", views=rgb, state=q+.001, instruction="right")
            self.assertIsNone(same_observation(root, "left.npz", "right.npz"))
            self.assertIsNone(same_observation(root, "left.npz", "left.npz"))


class PersistentIdentityTest(unittest.TestCase):
    def test_separate_apples_keep_their_identity_after_camera_order_swaps(self):
        nominal = [0., 0., 0., 0., 0., 0., 1.]
        anchors = actual_coordinates([fruit(40, .37), fruit(140, .56)], nominal)
        changed = [.04, 0., 0., 0., 0., 0., 1.]
        result = reassociate(anchors, [fruit(45, .52), fruit(128, .33), fruit(210, .74)], changed)
        self.assertEqual([r["uv"][0] for r in result["candidates"]], [128, 45])
        self.assertIsNone(reassociate(anchors, [fruit(45, .52), fruit(128, .25)], changed))

    def test_does_not_reassign_a_track_when_two_assignments_are_ambiguous(self):
        base = [0., 0., 0., 0., 0., 0., 1.]
        anchors = actual_coordinates([fruit(40, .37), fruit(140, .56)], base)
        self.assertIsNone(reassociate(anchors, [fruit(38, .367), fruit(42, .373), fruit(140, .56)], base))
