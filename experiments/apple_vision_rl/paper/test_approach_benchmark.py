"""Reproducibility, temporal leakage and geometry checks for the new cohort."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_benchmark import best_geometry, bundle, features, matched_pairs, score_geometry
from .approach_plan import schedule
from .timing_cues import SensorFrame


def sample(bilateral, along, across=0., station="a"):
    return dict(bilateral=bilateral, along=along, across=across, station=station, alignment=1., open=True)


class ApproachBenchmarkTests(unittest.TestCase):
    def test_schedule_repeats_the_native_endpoint_without_moving_the_tree(self):
        a = schedule(1,119,0)
        b = schedule(1,119,1)
        self.assertEqual(a,schedule(1,119,0))
        self.assertNotEqual(a,b)
        self.assertEqual([(r["along_mm"],r["jaw_mm"]) for r in (a[0],a[-1])], [(75,0),(75,0)])
        self.assertEqual(sorted((r["along_mm"],r["jaw_mm"]) for r in a[1:-1]),
                         [(0,0),(25,0),(50,0),(65,0),(75,-7),(75,7)])

    def test_pairs_exclude_easy_early_and_unmatched_station_negatives(self):
        rows = [sample(True,.075),sample(False,.074,.007),sample(False,.025),sample(False,.074,station="b"),
                sample(False,.066)]
        self.assertEqual(matched_pairs(rows),[(0,1)])

    def test_calibrated_geometry_does_not_admit_a_calibration_negative(self):
        plus = sample(True,.075,.0005)
        minus = sample(False,.075,.007)
        near = sample(False,.065,.0005)
        bounds = best_geometry([plus,minus,near])
        self.assertGreater(score_geometry(plus,*bounds),0.)
        self.assertLess(score_geometry(minus,*bounds),0.)
        self.assertLess(score_geometry(near,*bounds),0.)

    def test_learned_features_ignore_global_base_frame_choice(self):
        reference = SensorFrame(np.zeros(3),np.array([0.,0.,1.]),np.ones(2),np.zeros(24))
        current = SensorFrame(np.array([0.,.004,.075]),reference.axis,np.ones(2),np.ones(24))
        q = Rotation.from_euler("xyz",[.21,.18,.49])
        moved = lambda r: SensorFrame(q.apply(r.xyz)+[4.,1.,2.],q.apply(r.axis),r.opening,r.visual)
        original = features(current,reference,Rotation.identity())
        alternate = features(moved(current),moved(reference),q)
        np.testing.assert_allclose(original["fusion"],alternate["fusion"],atol=1e-7)
        np.testing.assert_allclose(alternate["pose"][:3],[0.,.004/.075,1.],atol=1e-7)

    def test_future_joint_feedback_cannot_enter_preclose_bundle(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"preclose.npz"
            np.savez_compressed(path,depth_ns=4_000_000_000,joint_ns=4_000_000_001,
                                wrist_rgb_ns=4_000_000_000, overview_ns=4_000_000_000)
            with self.assertRaisesRegex(ValueError,"not synchronized causally"):
                bundle(path)
