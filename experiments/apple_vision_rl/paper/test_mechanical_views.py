from itertools import permutations
import unittest

import numpy as np

from . import live_mechanical_wrist as live
from . import mechanical_park_diagnosis as parks
from . import mechanical_view_graph as graph
from . import mechanical_view_value as value
from . import wrist_view_q as wrist
from .active_views import FEATURE_DIM


EDGE = dict(duration_s=2.,path_l1_rad=.3)


def episode(views=None):
    return wrist.Episode(1,[.5,.2,.55],False,np.zeros(FEATURE_DIM),[np.array([i,0.,0.]) for i in range(6)],
                         views or {},[.5,.2,.55])


class MechanicalViewTest(unittest.TestCase):
    def test_trajectory_cost_and_endpoint_contract(self):
        v = graph.trajectory_record([[0.,0.],[.3,.2],[.2,.2]],[0.,.2,.5],[0.,0.],[.2,.2])
        self.assertAlmostEqual(v["path_l1_rad"],.6)
        self.assertEqual(v["duration_s"],.5)
        with self.assertRaisesRegex(ValueError,"time ordering"):
            graph.trajectory_record([[0.],[.2]],[0.,0.],[0.],[.2])
        with self.assertRaisesRegex(ValueError,"endpoints"):
            graph.trajectory_record([[0.],[.2]],[0.,.5],[.01],[.2])

    def test_reach_and_return_are_independent_requirements(self):
        home = graph.HOME
        edges = {(home,0):EDGE,(home,1):EDGE,(1,home):EDGE,(1,2):EDGE,(2,home):EDGE}
        self.assertEqual(value.legal_actions(edges,()),[1])
        self.assertEqual(value.legal_actions(edges,(1,)),[2])
        self.assertEqual(value.legal_actions(edges,(1,2)),[])

    def test_cost_includes_handoff_once_on_early_exhaustion(self):
        home = graph.HOME
        edges = {(home,0):EDGE,(0,home):EDGE,(0,1):EDGE,(1,home):EDGE}
        cases, graphs = [episode()], {1:edges}
        layers = value.transition_graph(cases,graphs,{})
        self.assertEqual(len(layers[wrist.HORIZON]),1)
        self.assertFalse(layers[wrist.HORIZON][0][-1])
        last = layers[wrist.HORIZON-1][0]
        self.assertTrue(last[-1])
        self.assertAlmostEqual(last[-2],-value.MOVE_REWARD-4.*value.TIME_WEIGHT)
        replay = value.replay(lambda e,h,g,a:a[0],cases,graphs,{},{1:[]})
        self.assertAlmostEqual(replay["mean_time_moved_s"],6.)
        self.assertAlmostEqual(replay["mean_joints_moved_l1_rad"],.9)
        self.assertEqual(replay["rows"][0]["order"],(0,1))

    def test_oracle_obeys_the_actual_ordered_edges(self):
        e = episode({i:dict(camera=[.05+.1*i,0.,0.,0.,0.,0.,1.],target=dict(
                        center_in_base=[.5,.2,.55],action_index=i)) for i in (0,1)})
        home = graph.HOME
        edges = {(home,0):EDGE,(0,home):EDGE,(1,home):EDGE,(1,0):EDGE}
        labels = {(1,i):{"strong":True} for i in (0,1)}
        self.assertFalse(value.possible(e,edges,labels))
        edges[0,1] = EDGE
        self.assertEqual(value.possible(e,edges,labels),[(0,1)])

    def test_failed_graph_edge_must_be_retained(self):
        rows = [dict(source=a,target=b,status="endpoint_unavailable")
                for a,b in permutations(graph.NODES,2)]
        self.assertEqual(graph.planned_edges({"edges":rows}),{})
        with self.assertRaisesRegex(ValueError,"retained"):
            graph.planned_edges({"edges":rows[:-1]})

    def test_live_click_uses_archived_depth_cue_not_annotations(self):
        identity = [0.,0.,0.,0.,0.,0.,1.]
        old = dict(cue=[.5,0.,0.],base=identity,true_center_in_base=[1.,1.,1.])
        click, x = live.sensor_reprojected_click(identity,identity,old)
        self.assertEqual(click,[320,240])
        np.testing.assert_allclose(x,[.5,0.,0.])
        click, _ = live.sensor_reprojected_click(identity,[0.,0.,.1,*identity[3:]],old)
        self.assertGreater(click[1],240)

    def test_transferred_residual_is_relative_to_carriage_orientation(self):
        nominal = [0.,0.,0.,0.,0.,0.,1.]
        shifted = [.03,.02,0.,0.,0.,0.,1.]
        alternate = [2.,3.,0.,0.,0.,1.,0.]
        actual = parks.transfer_residual(nominal,shifted,alternate)
        np.testing.assert_allclose(actual[:3],[1.97,2.98,0.],atol=1e-12)
        self.assertAlmostEqual(abs(np.dot(actual[3:],alternate[3:])),1.)

    def test_bootstrap_time_keeps_unadmitted_trees(self):
        runs = {"shortest":{"rows":[{"tree":3,"duration_s":7.}]},"fixed":{"rows":[{"tree":3,"duration_s":9.}]}}
        effect = value.paired_effect(runs,[2,3],"shortest","fixed","duration_s")
        self.assertAlmostEqual(effect["delta"],-1.)
        self.assertEqual(effect["paired_trees"],2)


if __name__=="__main__":
    unittest.main()
