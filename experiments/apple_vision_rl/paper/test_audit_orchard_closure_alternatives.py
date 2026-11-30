"""A distant collinear TCP must not appear to touch a finite stem."""

import unittest

import numpy as np

from .audit_orchard_closure_alternatives import distance


class StemDistanceTests(unittest.TestCase):
    def test_uses_finite_endpoints_and_original_stem_axes(self):
        centres = np.array([[0.,0.,0.],[1.,0.,0.]])
        axes = np.array([[0.,0.,1.],[1.,0.,0.]])
        tcp = np.array([[0.,0.,.4],[.8,0.,0.],[0.,.3,.1]])
        d = distance(tcp,centres,axes,np.array([.2,.3]))
        np.testing.assert_allclose(d[0,0],.2)
        np.testing.assert_allclose(d[1,1],0.,atol=1.e-8)
        np.testing.assert_allclose(d[2,0],.3)


if __name__ == "__main__":
    unittest.main()
