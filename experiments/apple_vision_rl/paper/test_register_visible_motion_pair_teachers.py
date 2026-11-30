"""New teachers must stay inside the originally checked chassis sweep."""

import unittest

import numpy as np

from .orchard_stowed_collection import offset
from .register_visible_motion_pair_teachers import shortened


class TeacherParkTests(unittest.TestCase):
    def test_shortening_preserves_the_sweep_at_yaw_wrap(self):
        nominal = [1.,4.,3.1]
        delta = [.12,.01,.18]
        task = dict(park=offset(nominal,delta),offset=delta)
        actual,shift = shortened(nominal,task,.66)
        np.testing.assert_allclose(actual,offset(nominal,[x*.66 for x in delta]))
        np.testing.assert_allclose(shift,[x*.66 for x in delta])
        with self.assertRaises(ValueError):
            shortened(nominal,task,.02)
        with self.assertRaises(ValueError):
            shortened(nominal,task|dict(park=[1.,4.,3.1]),.66)


if __name__ == "__main__":
    unittest.main()
