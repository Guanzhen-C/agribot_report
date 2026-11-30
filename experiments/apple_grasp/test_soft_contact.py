import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from soft_contact import checked_path, pad_contacts


def validity(*contacts):
    return SimpleNamespace(valid=not contacts, contacts=contacts)


def contact(link="manipulator_finger1", obstacle="orchard_branches", depth=.001):
    return SimpleNamespace(contact_body_1=link, body_type_1=0, contact_body_2=obstacle, body_type_2=1, depth=depth)


class SoftContactTests(unittest.TestCase):
    def test_accepts_only_small_terminal_pad_contact(self):
        self.assertEqual(pad_contacts(validity(contact()), .010), ({"manipulator_finger1"}, .001))

    def test_rejects_other_obstacles_early_contact_and_deep_contact(self):
        for item, distance in ((contact(), .013), (contact(link="manipulator_link4"), .010),
                                (contact(obstacle="base_link"), .010), (contact(depth=.002), .010),
                                (contact(depth=float("nan")), .010)):
            with self.subTest(item=item, distance=distance), self.assertRaises(RuntimeError):
                pad_contacts(validity(item), distance)

    def test_does_not_assume_unknown_invalid_state_is_soft(self):
        with self.assertRaises(RuntimeError):
            pad_contacts(SimpleNamespace(valid=False, contacts=[]), .004)

    def test_rejects_either_two_fingers_or_contact_between_samples(self):
        q0 = np.zeros(6)
        q1 = q0.copy()
        q1[0] = .032

        def fk(q):
            return q[:3], Rotation.identity()

        def one_pad(q):
            return validity(contact()) if q[0] >= .024 else validity()

        once = checked_path(np.array([q0, q1]), q0, fk, q1[:3], one_pad)
        self.assertEqual(once["allowed_pad"], "manipulator_finger1")
        self.assertGreater(once["samples_checked"], 2)

        def new_pad(q):
            return validity(contact(link="manipulator_finger2")) if q[0] > .028 else one_pad(q)

        with self.assertRaisesRegex(RuntimeError, "Both"):
            checked_path(np.array([q0, q1]), q0, fk, q1[:3], new_pad)

        def earlier_wood(q):
            return validity(contact()) if .010 < q[0] < .017 else one_pad(q)

        with self.assertRaisesRegex(RuntimeError, "terminal"):
            checked_path(np.array([q0, q1]), q0, fk, q1[:3], earlier_wood)


if __name__ == "__main__":
    unittest.main()
