"""Tests for route-pass evidence and stopping witnesses independent of host time."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np

from .full_orchard_batch_queue import group_parks, park_alternatives, shortlist
from .full_orchard_campaign import pick_unattempted
from .full_orchard_collect import (FIXED_PARKING_LIBRARY, OptionalStopUnreached, ParkingPrecisionError,
                                  add_fixed_parking, can_leave_optional_stop,
                                  cargo_positions, collect_route, ordered_passages, parked, requalify_park,
                                  stowed_for_unload, terminal_speed_limit)
from .full_orchard_coverage import lateral_parks
from .full_orchard_fitting import split
from .full_orchard_transition_fit import exposure_schedule
from .full_orchard_pass_queue import path_check


class FullOrchardCollectionTest(unittest.TestCase):
    def test_fixed_parking_only_changes_the_generated_world(self):
        with TemporaryDirectory() as tm:
            root = Path(tm)
            world = root/"world.sdf"
            world.write_text('<sdf><world><model name="orchard_geometry"/></world></sdf>')
            plugin = root/FIXED_PARKING_LIBRARY
            plugin.touch()
            link = root/"source.sdf"
            link.symlink_to(world)
            with self.assertRaises(ValueError):
                add_fixed_parking(link,plugin)
            add_fixed_parking(world,plugin)
            node = ET.parse(world).find("world")
            self.assertEqual(node.find("model").get("name"),"orchard_geometry")
            self.assertEqual(node.find("plugin").get("filename"),str(plugin))
            with self.assertRaises(ValueError):
                add_fixed_parking(world,plugin)

    def test_passages_must_be_observed_in_order(self):
        points = [[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]
        trace = [dict(pose=p,sim_time_sec=t) for t,p in enumerate(points)]
        found = ordered_passages(trace,points)
        self.assertEqual([r['waypoint'] for r in found],[1,2,3])
        self.assertEqual([r['sim_time_sec'] for r in found],[0,1,2])
        self.assertEqual(len(ordered_passages(trace[1:2]+trace[:1]+trace[2:],points)),1)

    def test_stationary_witness_joins_by_receive_time_and_actual_pose(self):
        base = [2.,4.,.04,0.,0.,0.,1.]
        obs = dict(base_in_world=base,stamp=1_670_000_000.)
        state = SimpleNamespace(received_at=14.95,stamp_ns=54_000_000_000,pose=base,twist=(0.,0.))
        bridge = SimpleNamespace(sample=lambda:(state,state.stamp_ns),allowed=False)
        arm = SimpleNamespace(wait_observation=lambda:obs,received=14.92)
        node = SimpleNamespace(wait_sim=lambda _:None,harvester=arm,bridge=bridge,
                               manifest=dict(pickup_position_tolerance_m=.10,pickup_yaw_tolerance_rad=.15))
        with patch('time.monotonic',return_value=15.):
            self.assertEqual(parked(None,node,[2.,4.,0.])['drive_stamp_sec'],54.)
            with self.assertRaises(ParkingPrecisionError) as mild:
                parked(None,node,[2.11,4.,0.])
            self.assertEqual(mild.exception.observation["drive_stamp_sec"],54.)
            self.assertTrue(mild.exception.permits_route_continuation(node.manifest))
            with self.assertRaises(ParkingPrecisionError) as severe:
                parked(None,node,[2.24,4.,0.])
            self.assertFalse(severe.exception.permits_route_continuation(node.manifest))
            bridge.allowed=True
            with self.assertRaises(RuntimeError):
                parked(None,node,[2.,4.,0.])
            bridge.allowed=False
            arm.received=13.5
            with self.assertRaises(RuntimeError):
                parked(None,node,[2.,4.,0.])

    def test_lateral_parking_keeps_arc_and_yaw(self):
        positions,off = lateral_parks([[4.,3.,5.,0.],[8.,6.,9.,np.pi/2]],offsets=(0.,.75))
        np.testing.assert_array_equal(positions[:,0],[4.,4.,8.,8.])
        np.testing.assert_allclose(positions[:,1:3],[[3.,5.],[3.,5.75],[6.,9.],[5.25,9.]])
        np.testing.assert_array_equal(off,[0.,.75,0.,.75])

    def test_native_preflight_requires_order_and_terminal_heading(self):
        points = [[1.,2.,0.],[3.,4.,0.]]
        self.assertTrue(path_check([[0.,0.,0.],*points],"succeeded",points)["accepted"])
        self.assertFalse(path_check([[0.,0.,0.],*reversed(points)],"succeeded",points)["accepted"])
        self.assertFalse(path_check([points[0],[3.,4.,.22]],"succeeded",points)["accepted"])

    def test_confirm_tray_contents_in_rotated_vehicle_frame(self):
        half = np.sqrt(.5)
        obs = dict(base_in_world=[3., 8., .2, 0., 0., half, half], fruits=[
            dict(model="in_tray", socket_in_world=[2.92, 7.94, .512], orientation_in_world=[0.,0.,0.,1.]),
            dict(model="on_tree", socket_in_world=[2.92, 8.54, .512], orientation_in_world=[0.,0.,0.,1.])])
        owned = cargo_positions(obs, ["in_tray","on_tree","missing"])
        self.assertEqual([r["inside_tray"] for r in owned], [True,False,False])
        np.testing.assert_allclose(owned[0]["center_in_base"], [-.06,.08,.28])
        self.assertIsNone(owned[-1]["center_in_base"])

    def test_unload_stow_includes_all_six_arm_and_two_finger_joints(self):
        from agribot_hil_apple import arm_preflight

        given = dict(zip(arm_preflight.JOINTS+arm_preflight.FINGERS,arm_preflight.STOW,strict=True))
        self.assertTrue(stowed_for_unload(arm_preflight,given))
        finger = arm_preflight.FINGERS[0]
        self.assertFalse(stowed_for_unload(arm_preflight,given | {finger:given[finger]-.0006}))
        self.assertFalse(stowed_for_unload(arm_preflight,{k:v for k,v in given.items() if k!=finger}))

    def test_minor_parking_miss_does_not_drop_a_waypoint_or_move_the_arm(self):
        def obs(x, stamp):
            return dict(base_in_world=[x,0.,0.,0.,0.,0.,1.],drive_stamp_sec=stamp,fruits=[])
        arm = SimpleNamespace(wait_observation=Mock(return_value=obs(0.,0.)),transit_hold=Mock(),
                              parking_fixture=Mock(),report=dict(harvested=[]))
        bridge = SimpleNamespace(sample=Mock(side_effect=[
            (SimpleNamespace(stamp_ns=t*10**9),0) for t in (0,5)]))
        mission = SimpleNamespace(navigator=Mock(),harvester=arm,bridge=bridge,report={},navigate_profile=Mock(),
                                  manifest=dict(pickup_position_tolerance_m=.1,pickup_yaw_tolerance_rad=.15,
                                                return_position_tolerance_m=.25),save=Mock(),event=Mock())
        spec = dict(start=[0.,0.,0.],fixed_waypoints=[[2.,0.,0.],[4.,0.,0.]],legs=[
            dict(goals=[[2.,0.,0.]],passes=[1],harvest=dict(pose=[2.,0.,0.],sites=["background_1"])),
            dict(goals=[[4.,0.,0.]],passes=[2],harvest=None)])
        rows = [dict(pose=[x,0.],sim_time_sec=t,permitted=permitted) for x,t,permitted in
                ((.4,1,True),(1.89,5,False),(2.6,6,True),(4.,10,False))]
        module = "experiments.apple_vision_rl.paper.full_orchard_collect."
        with patch(module+"parked",side_effect=[ParkingPrecisionError(obs(1.89,5.),.11,.05),obs(4.,10.)]), \
                patch(module+"read_trace",return_value=rows), patch(module+"save_pick") as pick:
            collect_route(None,mission,spec,Path(),Path(),{},None,{})
        self.assertEqual(mission.navigate_profile.call_count,2)
        self.assertEqual(mission.report["status"],"complete_route")
        self.assertFalse(mission.report["harvest_retained"])
        self.assertEqual(mission.report["refused"][0]["xy_error_m"],.11)
        self.assertEqual(mission.report["refused"][0]["site"],"background_1")
        pick.assert_not_called()
        arm.parking_fixture.assert_not_called()

    def test_virtual_stop_skip_requires_free_pose_and_does_not_drop_fixed_points(self):
        def obs(x, stamp):
            return dict(base_in_world=[x,0.,0.,0.,0.,0.,1.],drive_stamp_sec=stamp,fruits=[])
        module = "experiments.apple_vision_rl.paper.full_orchard_collect."
        for free in (True,False):
            with self.subTest(clear_footprint=free):
                arm = SimpleNamespace(wait_observation=Mock(return_value=obs(0.,0.)),transit_hold=Mock(),
                                      parking_fixture=Mock(),report=dict(harvested=[]))
                bridge = SimpleNamespace(sample=Mock(side_effect=[
                    (SimpleNamespace(stamp_ns=t*10**9),0) for t in (0,5)]))
                mission = SimpleNamespace(navigator=Mock(),harvester=arm,bridge=bridge,report={},
                    navigate_profile=Mock(side_effect=[OptionalStopUnreached("stalled"),None]),
                    manifest=dict(pickup_position_tolerance_m=.1,pickup_yaw_tolerance_rad=.15,
                                  return_position_tolerance_m=.25),save=Mock(),event=Mock())
                spec = dict(start=[0.,0.,0.],fixed_waypoints=[[1.,0.,0.],[4.,0.,0.]],legs=[
                    dict(goals=[[1.,0.,0.],[2.,0.,0.]],passes=[1],harvest=dict(pose=[2.,0.,0.],sites=["background_1"])),
                    dict(goals=[[4.,0.,0.]],passes=[2],harvest=None)])
                rows = [dict(pose=[x,0.],sim_time_sec=t,permitted=permitted) for x,t,permitted in
                        ((.4,1,True),(1.78,5,False),(2.6,6,True),(4.,10,False))]
                grid = SimpleNamespace(covers_footprint=Mock(return_value=free))
                safe_footprint = lambda stop, goal:can_leave_optional_stop(stop,goal,grid,[])
                def replay():
                    collect_route(None,mission,spec,Path(),Path(),{},None,{},can_leave=safe_footprint)
                with patch(module+"parked",side_effect=[obs(1.78,5.),obs(4.,10.)]), \
                        patch(module+"read_trace",return_value=rows), patch(module+"save_pick") as pick:
                    if free:
                        replay()
                        self.assertEqual(mission.report["status"],"complete_route")
                        self.assertEqual(mission.report["refused"][0]["error"],"stalled")
                        self.assertEqual(mission.navigate_profile.call_count,2)
                    else:
                        with self.assertRaises(OptionalStopUnreached):
                            replay()
                        self.assertEqual(mission.navigate_profile.call_count,1)
                    pick.assert_not_called()
                arm.parking_fixture.assert_not_called()

    def test_park_review_checks_actual_footprint_without_loosening_heading(self):
        obs = dict(base_in_world=[2.112,4.,.04,0.,0.,0.,1.])
        profile = dict(pickup_yaw_tolerance_rad=.15)
        grid, foot = SimpleNamespace(covers_footprint=Mock(return_value=True)), [[-.3,-.2],[.3,.2]]
        result = requalify_park(ParkingPrecisionError(obs,.112,.04),profile,grid,foot)
        self.assertEqual(result["actual_pose"],[2.112,4.,0.])
        grid.covers_footprint.assert_called_once_with(result["actual_pose"],foot)
        self.assertIsNone(requalify_park(ParkingPrecisionError(obs,.141,.03),profile,grid,foot))
        self.assertIsNone(requalify_park(ParkingPrecisionError(obs,.117,.17),profile,grid,foot))
        grid.covers_footprint.return_value = False
        self.assertIsNone(requalify_park(ParkingPrecisionError(obs,.112,.04),profile,grid,foot))

    def test_speed_limit_applies_only_on_the_tail_of_the_simulated_path(self):
        self.assertEqual(terminal_speed_limit(12.),0.)
        self.assertEqual(terminal_speed_limit(1.80),0.)
        self.assertAlmostEqual(terminal_speed_limit(1.25),.19)
        self.assertAlmostEqual(terminal_speed_limit(.67),.08)
        self.assertAlmostEqual(terminal_speed_limit(0.),.08)

    def test_paired_transition_schedule_uses_before_and_after_from_the_same_pick(self):
        demos = [np.asarray([0,1,2,3]),np.asarray([0,3,1,2])]
        rows = list(exposure_schedule(demos,4,1,2,31,20))
        self.assertEqual(rows,list(exposure_schedule(demos,4,1,2,31,20)))
        for row in rows[::3]:
            a,b = row["indices"]
            self.assertTrue(row["paired"])
            self.assertEqual(a[0],b[0])
            self.assertEqual([demos[i][j] for i,j in (a,b)],[1,2])

    def test_batch_merges_only_identical_parks(self):
        park = dict(arc_m=2.,pose=[2.,1.,0.])
        later = dict(arc_m=5.,pose=[5.,1.,0.])
        cases = [[later],[park],[park]]
        grouped = group_parks(["c","a","b"],cases,[0,0,0])
        self.assertEqual([r["sites"] for r in grouped], [["a","b"],["c"]])
        self.assertNotIn("sites",park)
        with self.assertRaisesRegex(ValueError,"same route station"):
            group_parks(["a","b"],[[park],[park|dict(pose=[2.,2.,0.])]],[0,0])
        with self.assertRaisesRegex(ValueError,"drive travel"):
            group_parks(["a","b"],[[park],[park|dict(arc_m=2.1)]],[0,0])

    def test_batch_alternatives_are_bounded_and_ranked(self):
        ranks = list(park_alternatives([[None]*8]*24,25))
        self.assertEqual(ranks[0], (0,)*24)
        self.assertEqual(len(set(ranks)), 25)
        self.assertEqual([sum(r) for r in ranks], [0]+[1]*24)
        self.assertEqual(list(park_alternatives([[None],[None]*2],20)), [(0,0),(0,1)])

    def test_queue_leaves_other_fruit_available_in_later_batches(self):
        rows = [dict(site=str(i),tree=i//2,parks=[dict(arc_m=i)]) for i in range(8)]
        first = shortlist(rows,set(),4)
        self.assertEqual(first,["0","2","4","6"])
        self.assertEqual(shortlist(rows,set(first),4),["1","3","5","7"])

    def test_campaign_selects_new_trees_before_revisiting_and_does_not_erase_vetoes(self):
        rows = [dict(site=str(i),tree=i//2,preferred_park=dict(arc_m=i),quality_score=i,
                     favorable_for_early_batch=i<7) for i in range(8)]
        self.assertEqual(pick_unattempted(rows,{"0"},{"2","4"},4),["1","3","5","6"])
        self.assertEqual(pick_unattempted(rows,{"0"},{"2","4"},5),["1","3","5","6","7"])
        self.assertEqual(len(rows),8)

    def test_full_route_training_holdouts_are_disjoint_at_tree_level(self):
        rows = [dict(tree=i//2,site=str(i)) for i in range(14)]
        groups = split(rows,{0,1},2)
        tree_sets = [{r["tree"] for r in groups[k]} for k in ("training","validation","test")]
        self.assertEqual([len(t) for t in tree_sets],[3,2,2])
        self.assertTrue({0,1} <= tree_sets[0])
        self.assertEqual(len(set.union(*tree_sets)),7)
        other = split(rows[::-1],{0,1},2)
        self.assertEqual({r["site"] for r in groups["test"]},{r["site"] for r in other["test"]})
        with self.assertRaisesRegex(ValueError,"four trees"):
            split(rows[:6],set())
        with self.assertRaisesRegex(ValueError,"untouched"):
            split(rows,set(range(6)))
