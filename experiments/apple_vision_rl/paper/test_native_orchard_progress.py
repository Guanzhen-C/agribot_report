"""Calibrated progress pairing, registration, and matched input ablations."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from . import native_orchard_progress as progress
from .native_orchard_progress_fit import augment


class MeasuredApproachTest(unittest.TestCase):
    def test_depth_registration_matches_scene_motion_not_just_difference(self):
        grid = progress.RAW_GRID
        dims = tuple(len(a) for a in grid[:2])
        plane = np.full(dims,.16)
        identity = Rotation.identity()
        start = np.zeros(3),identity
        later = np.array([.06,0.,0.]),identity
        after = progress.register(plane,start,np.full(dims,.10),later,grid)
        self.assertAlmostEqual(after["depth_travel_m"],.06)
        self.assertGreater(after["matched"],200)
        stale = progress.register(plane,start,plane,later,grid)
        self.assertIsNone(stale["depth_travel_m"])
        self.assertEqual(stale["support"],0.)

    def test_physical_comparator_can_abstain_or_detect_incomplete_stroke(self):
        witness = dict(active=True,axis_travel_m=.051,lateral_m=.001)
        self.assertEqual(progress.geometric_baseline(witness),"ADVANCE")
        self.assertEqual(progress.geometric_baseline(witness|dict(axis_travel_m=.075)),"CLOSE")
        self.assertEqual(progress.geometric_baseline(witness|dict(axis_travel_m=.075,lateral_m=.008)),"ABSTAIN")
        self.assertEqual(progress.geometric_baseline(dict(active=False)),"ABSTAIN")

    def test_every_ablation_has_the_same_input_dimensions_and_native_fields(self):
        s = np.arange(26,dtype=np.float32)
        more = np.asarray([-1.,.4,.9],dtype=np.float32)
        for mode,wanted in (("static",[0.,0.,0.]),("measured_axis",[-1.,0.,0.]),
                            ("axis_and_depth",[-1.,.4,.9])):
            with self.subTest(mode=mode):
                x = augment(s,more,mode)
                self.assertEqual(x.shape,(progress.STATE_SIZE,))
                self.assertTrue(np.array_equal(x[:26],s))
                self.assertTrue(np.allclose(x[26:],wanted))
        self.assertTrue(np.allclose(more,[-1.,.4,.9]))
