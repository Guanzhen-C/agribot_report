import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .orchard_anchor_handoff_reference import middle
from .orchard_anchor_route_bank import MENU, routes
from .orchard_anchor_route_value import PRICE, backward, rollout


class AnchorRouteTests(unittest.TestCase):
    def test_two_independent_views_have_the_same_checked_terminal(self):
        turn = Rotation.from_euler("xyz",[.2,-.18,.6])
        origin = [0.,1.,2.,*turn.as_quat()]
        terminal = [*(np.asarray(origin[:3])+turn.apply([0.,0.,.059])),*origin[3:]]
        bank = routes(origin,terminal)
        self.assertEqual(set(bank),set(MENU))
        self.assertEqual(bank["forward"][0],origin)
        for key,(first,second,end,home) in bank.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(np.linalg.norm(np.subtract(first[:3],second[:3])),.018)
                self.assertEqual(end,terminal)
                self.assertEqual(home,origin)
                if key.startswith("aimed"):
                    r = Rotation.from_quat(first[3:]).inv().apply(np.subtract(end[:3],first[:3]))
                    self.assertLess(np.linalg.norm(r[:2]),1e-8)

    def test_match_mean_preserves_orientation_and_midpoint(self):
        result = middle([[0.,0.,0.,0.,0.,0.,1.],[.0005,0.,0.,0.,0.,0.,-1.]])
        self.assertEqual(result[:3],[.00025,0.,0.])
        self.assertAlmostEqual(Rotation.from_quat(result[3:]).magnitude(),0.)

    def test_nonproductive_look_consumes_real_first_view_time(self):
        bad = dict(anchor_ready=False, first_s=.8, elapsed_s=6., useful=False, planned_s=5.7,
                   projected_block=[0.,0.])
        good = bad|dict(anchor_ready=True,useful=True)
        row = dict(tree=5,profile="natural",status="available",transitions={"forward":bad,"aimed_minus":good})
        fixed = rollout(row,"forward")
        best = rollout(row,"oracle")
        self.assertEqual(fixed["time_s"],.8)
        self.assertAlmostEqual(fixed["utility"],-.8*PRICE)
        self.assertEqual(best["choice"],"aimed_minus")
        self.assertTrue(best["useful"])
        self.assertEqual(best["time_s"],6.)

    def test_sequential_fit_uses_independent_tree_support(self):
        d = []
        for tree in (1,2,3):
            for improve in (False,True):
                d.append(dict(tree=tree,choice="forward",initial=[float(improve),0.],
                 after_first=[float(improve),.2,1.],anchor_ready=True,first_s=.8,elapsed_s=6.,useful=improve))
        self.assertIsNone(backward(d[:4],124))
        self.assertEqual(set(backward(d,124)),{"fitted_q","one_stage","continue_q"})
