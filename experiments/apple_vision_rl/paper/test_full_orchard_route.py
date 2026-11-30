"""Keep the stock waypoint order when additional harvesting goals are introduced."""

import math
import unittest

from .full_orchard_route import ordered_legs, route_samples


class FullOrchardRouteTest(unittest.TestCase):
    def setUp(self):
        self.anchors = [dict(waypoint=i, arc_m=5.*i, pose=[5.*i,0.,0.]) for i in range(1,24)]

    def test_no_stop_keeps_every_original_point(self):
        leg, = ordered_legs(self.anchors,[])
        self.assertEqual(leg['passes'],list(range(1,24)))
        self.assertEqual(leg['goals'],[p['pose'] for p in self.anchors])
        self.assertIsNone(leg['harvest'])

    def test_single_and_multiple_stops_keep_original_order_and_finish(self):
        a = dict(arc_m=12.5,pose=[12.5,.7,0.],sites=['a'])
        b = dict(arc_m=102.5,pose=[102.5,-.7,0.],sites=['b'])
        for stops in ([a],[a,b]):
            legs = ordered_legs(self.anchors,stops)
            self.assertEqual([i for row in legs for i in row['passes']],list(range(1,24)))
            self.assertEqual([row['goals'][-1] for row in legs[:-1]],[s['pose'] for s in stops])
            self.assertEqual(legs[-1]['goals'][-1],self.anchors[-1]['pose'])
        with self.assertRaises(ValueError):
            ordered_legs(self.anchors,[b,a])

    def test_at_exact_end_use_the_same_waypoint_once(self):
        last = self.anchors[-1]
        leg, = ordered_legs(self.anchors,[last|dict(sites=['last'])])
        self.assertEqual(leg['goals'][-1],last['pose'])
        self.assertEqual(len(leg['goals']),23)
        with self.assertRaises(ValueError):
            ordered_legs(self.anchors,[last|dict(pose=[115.,.1,0.])])

    def test_interpolation_does_not_turn_across_the_pi_boundary(self):
        _, samples = route_samples([[0.,0.,3.13],[.1,0.,-3.13]],spacing=.05)
        self.assertAlmostEqual(abs(float(samples[1,3])),math.pi)
        self.assertAlmostEqual(float(samples[-1,0]),.1)
