from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from . import register_driven_open_approach as enrollment


class DrivenOpenApproachTest(unittest.TestCase):
    @staticmethod
    def frame(d, slot, position, gap=.0178):
        q = np.asarray(enrollment.driven.stock.STOW,dtype=float).copy()
        q[0] += position
        q[-2:] = gap/2.
        return dict(stamp=slot*1_100_000_000,joints=q,tcp=np.array([d,0.,0.,0.,0.,0.,1.,gap]),
                    raw=Path(f"chunk_{slot:04d}.npz"))

    def setUp(self):
        self.plant = SimpleNamespace(lower=np.full(6,-7.),upper=np.full(6,7.))
        self.stem = np.zeros(3)
        self.attitude = Rotation.from_euler("z",90.,degrees=True)

    def test_registers_real_outward_motion_with_original_opening(self):
        rows = [self.frame(.219,1,.40),self.frame(.235,2,.43),self.frame(.162,3,.82),self.frame(.163,4,.88)]
        result = enrollment.choose(rows,self.plant,self.stem,self.attitude,2)
        self.assertEqual([r["role"] for r in result],["open_drift","open_misalignment"])
        self.assertEqual(result[0]["after_stamp"],rows[1]["stamp"])
        self.assertNotIn("staging_total_gap_m",result[0])
        np.testing.assert_array_equal(result[0]["joints"],rows[0]["joints"])

    def test_drops_closed_jaw_large_gap_and_substantially_approaching_samples(self):
        for rows in ([self.frame(.219,1,.40),self.frame(.235,2,.43,gap=.004)],
                     [self.frame(.219,1,.40),self.frame(.255,5,.43)],
                     [self.frame(.219,1,.40),self.frame(.195,2,.43)]):
            self.assertEqual(enrollment.choose(rows,self.plant,self.stem,self.attitude,2),[])

    def test_cannot_reuse_a_measured_timestamp(self):
        with self.assertRaises(ValueError):
            enrollment.choose([self.frame(.219,1,.40),self.frame(.255,1,.43)],
                              self.plant,self.stem,self.attitude,2)
