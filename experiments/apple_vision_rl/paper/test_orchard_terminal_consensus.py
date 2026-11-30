"""Require both real anchors even if a conditioned mask would otherwise look valid."""

import unittest

import numpy as np

from parked_scene import TCP
from .orchard_terminal_consensus import distances, two_axes


class TerminalConsensusTests(unittest.TestCase):
    @staticmethod
    def pose(z=0.):
        return [0.,0.,z,0.,0.,0.,1.]

    def case(self):
        base = self.pose()
        late = dict(tcp=self.pose(.05),base=base,stamp=11_000_000_000)
        earlier = [dict(tcp=self.pose(z),base=base,stamp=stamp,
            axis=[[-.015,0.,TCP[2]+.05-z],[.015,0.,TCP[2]+.05-z]])
            for z,stamp in ((0.,2_000_000_000),(.024,3_000_000_000))]
        return earlier,late

    def test_stale_pair_is_not_made_valid_by_static_geometry(self):
        a,b = self.case()
        self.assertIsNotNone(two_axes(a,b,live=True))
        a[0]["stamp"] -= 1_000_000_001
        self.assertIsNone(two_axes(a,b,live=True))
        self.assertIsNotNone(two_axes(a,b,live=False))

    def test_disagreement_veto_and_true_depth_distance(self):
        a,b = self.case()
        _,_,combined = two_axes(a,b,live=True)
        self.assertTrue(np.allclose(distances(np.array([[0.,0.,TCP[2]],[0.,.002,TCP[2]]]),combined),[0.,.002]))
        for v in a[1]["axis"]:
            v[1] = .002
        self.assertIsNone(two_axes(a,b,live=True))
