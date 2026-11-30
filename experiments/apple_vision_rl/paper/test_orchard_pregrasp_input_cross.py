import unittest

import numpy as np

from .orchard_pregrasp_input_cross import cross


class PregraspCrossTest(unittest.TestCase):
    def test_depth_map_and_summary_have_independent_sources(self):
        image = np.arange(3*3*4*4, dtype=np.uint8).reshape((3,3,4,4))
        state = np.arange(30, dtype=np.float32)
        before = dict(views=image, state=state)
        after = dict(views=image+71, state=state+49.)
        rendered, mixed = cross((before,after), (1,0,1,0,0))
        np.testing.assert_array_equal(rendered[0], after["views"][0])
        np.testing.assert_array_equal(rendered[1:], before["views"][1:])
        np.testing.assert_array_equal(mixed[26:28], after["state"][26:28])
        np.testing.assert_array_equal(mixed[:26], state[:26])
        np.testing.assert_array_equal(before["state"], np.arange(30, dtype=np.float32))
