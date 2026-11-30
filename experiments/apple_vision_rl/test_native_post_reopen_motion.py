import unittest

import numpy as np

from .build_native_post_reopen_motion import KINDS, observed_direction
from .continuous_chunk import MAX_GAP_M
from .parked_scene import STOW


class NativePostReopenMotionTests(unittest.TestCase):
    def test_staying_still_after_reopen_is_not_recovery(self):
        pose = np.array([0.,0.,0.,0.,0.,0.,1.,MAX_GAP_M])
        first = STOW+.2
        self.assertIsNone(observed_direction(pose,pose,first,first,np.array([1.,0.,0.]),True))
        self.assertEqual(observed_direction(pose,pose,first,STOW,np.array([1.,0.,0.]),True),KINDS[0])

    def test_empty_closed_prefix_does_not_count_as_reentry(self):
        a = np.array([0.,0.,0.,0.,0.,0.,1.,MAX_GAP_M])
        b = a.copy()
        b[0] += .04
        goal = np.array([1.,0.,0.])
        self.assertEqual(observed_direction(a,b,STOW,STOW,goal,False),KINDS[1])
        b[7] = .003
        self.assertIsNone(observed_direction(a,b,STOW,STOW,goal,False))
