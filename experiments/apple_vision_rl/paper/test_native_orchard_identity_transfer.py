"""Qualification tests for leaving the shipped orchard intact in research runs."""

import unittest

from .native_orchard_direction_budget import PREFIX, diverse_first
from .native_orchard_identity_transfer import confirm_selection, with_pickup
from .native_orchard_views import rank


TARGET = "harvest_apple_6"
CONTEXT = "harvest_apple_7"
CASE = dict(target=TARGET, context=CONTEXT, side="right", park=[30.7,31.87,3.14])


class HeldoutIdentityTest(unittest.TestCase):
    def test_mission_changes_only_the_existing_pickup(self):
        stop, approach = [30.7,31.77,3.14], [32.2,31.77,3.14]
        source = dict(park=stop, outbound_via=[approach,stop], pickup_stops=[
                      dict(park=stop,target_models=["harvest_apple_5",CONTEXT])],
                      fixed_route_points=[[1,2],[3,4],[5,6]], route_sequence=[1,2,3],
                      spawn=[3.,2.,.1,0.], finish=[5,6,0], apples=["native fruit manifest"],
                      branch_anchors=["native attachment"], completion_via=[[5,6,0.]])
        m = with_pickup(source,CASE)
        self.assertEqual({k for k in m if m[k] != source[k]}, {"park","outbound_via","pickup_stops"})
        self.assertEqual(m["outbound_via"], [approach,CASE["park"]])
        self.assertEqual(m["pickup_stops"], [dict(park=CASE["park"],target_models=[TARGET,CONTEXT])])
        self.assertEqual(source["pickup_stops"][0]["park"], stop)

    def test_guard_uses_observed_side_and_separate_visible_identities(self):
        two = [dict(model=CONTEXT,u=270,red_pixels=32), dict(model=TARGET,u=310,red_pixels=43)]
        confirm_selection(CASE,two,"SELECT_RIGHT")
        for invalid, action in (([two[1]|dict(u=270), two[0]|dict(u=310)],"SELECT_RIGHT"),
                                (two,"SELECT_LEFT"), (two[:1],"SELECT_RIGHT"),
                                ([two[0],two[1]|dict(red_pixels=15)],"SELECT_RIGHT"),
                                ([two[0],two[1]|dict(u=294)],"SELECT_RIGHT"),
                                ([two[0],two[1]|dict(model="harvest_apple_5")],"SELECT_RIGHT")):
            with self.subTest(choices=invalid,action=action), self.assertRaises(RuntimeError):
                confirm_selection(CASE,invalid,action)

    def test_rank_vetoes_parking_drift_and_prioritizes_a_small_movement(self):
        def pose(id_, x, strength, flipped=False):
            good = {CONTEXT:dict(u=260,joint_support=strength),TARGET:dict(u=295,joint_support=strength)}
            bad = {CONTEXT:good[TARGET],TARGET:good[CONTEXT]}
            return dict(state="captured",id=id_,park=[x,0,0],
                        conditions=[{"support":good},{"support":bad if flipped else good}])

        poses = [pose("flip",.01,90,True),pose("missing",0,15),pose("small",.1,17),pose("large",.2,51)]
        found = rank(poses,[TARGET],[CONTEXT],[0,0,0])
        self.assertEqual([(r["id"],r["side"]) for r in found],[("small","right"),("large","right")])

    def test_direction_trial_only_reorders_complete_original_roster(self):
        extra = [(0.,-.2,"second"),(0.,.45,"third")]
        coarse = [(*angle,object()) for angle in reversed(PREFIX)]
        stock = extra[:1]+coarse+extra[1:]
        result = diverse_first(stock)
        self.assertEqual([item[:2] for item in result[:len(PREFIX)]],list(PREFIX))
        self.assertEqual(result[len(PREFIX):],extra)
        self.assertCountEqual(result,stock)
        with self.assertRaises(ValueError):
            diverse_first(stock[:-2])
