"""Only actually observed empty closures may initialize the recovery teacher."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .collect_actual_empty_jaw_recovery import empty_observations, visited


class EmptyJawRegisterTests(unittest.TestCase):
    def test_does_not_relabel_open_or_after_contact_observations(self):
        plant = SimpleNamespace(lower=np.full(6,-7.),upper=np.full(6,7.))
        arm = np.asarray(visited.stock.STOW[:6]).copy()
        arm[0] += .30
        tcp = np.array([.2,.1,.3,0.,0.,0.,1.,.005])
        common = dict(tcp=tcp,joints=np.r_[arm,.0025,.0025])
        open_row = common|dict(stamp=900_000_000,joints=np.r_[arm,.0089,.0089])
        expected = common|dict(stamp=1_000_000_000)
        later = common|dict(stamp=1_910_000_000)
        found = empty_observations([open_row, expected, later],2_000_000_000,plant,
                                   np.array([.41,.1,.3]),Rotation.identity(),2)
        self.assertEqual([r["stamp"] for r in found],[expected["stamp"]])
        self.assertAlmostEqual(found[0]["distance"],.21)
        self.assertEqual(found[0]["role"],"actual_empty_close")


if __name__ == "__main__":
    unittest.main()
