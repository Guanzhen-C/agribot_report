from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from harvest_agent import HarvestAgent, validate
from mission_planning import failed_exit_lanes


def tool(name, arguments="{}"):
    return {"type": "function_call", "name": name, "call_id": "call-test", "arguments": arguments}


class HarvestAgentTests(unittest.TestCase):
    def test_only_current_exact_integer_ids_are_accepted(self):
        options = {"inspect_view": [1]}
        self.assertEqual(validate(tool("inspect_view", '{"view_id":1}'), options), ("inspect_view", 1))
        for raw in ('{"view_id":true}', '{"view_id":2}', '{"view_id":1,"other":0}'):
            with self.assertRaises(ValueError):
                validate(tool("inspect_view", raw), options)
        with self.assertRaises(ValueError):
            validate(tool("continue_pick"), options)

    def test_recovery_only_offers_planned_alternate_views(self):
        with TemporaryDirectory() as directory:
            agent = HarvestAgent("选红苹果", Path(directory))
            agent.choose = Mock(side_effect=[("select_apple", 1), ("inspect_view", 3)])
            agent.log = Mock()
            arm = Mock()
            arm.plan.side_effect = ["initial path", RuntimeError("blocked"), "screened alternate"]
            candidates = [(0.4, "front", "fruit")]
            frames = [(np.array([n, 0, 0]), None, None) for n in range(3)]
            metrics = {"panorama": {"candidates": [{"id": 1}], "sectors": []}, "wrist": []}
            attempts = agent.views(arm, candidates, None, metrics, Mock(return_value=frames))
            self.assertEqual(next(attempts)[-1], "initial path")
            agent.feedback = "stem_not_visible"
            self.assertEqual(next(attempts)[-1], "screened alternate")
            self.assertEqual(agent.choose.call_args.args[3], {"skip": [], "inspect_view": [3]})
            self.assertTrue(agent.recovering)
            self.assertEqual(metrics["agent"]["wrist_views"], 2)

    def test_old_motion_start_is_rejected(self):
        arm = Mock(joints={"j": .02})
        path = SimpleNamespace(joint_names=["j"], points=[SimpleNamespace(positions=[0.])])
        with self.assertRaisesRegex(RuntimeError, "starting state"):
            HarvestAgent.check_start(arm, path)

    def test_supplied_joint_hint_seeds_ik_without_changing_measured_plan_start(self):
        agent = HarvestAgent("选红苹果", Path("."))
        start = SimpleNamespace(joint_state=SimpleNamespace(position=[0.] * 6 + [.008, .008]))
        seeded = object()
        arm = Mock()
        arm.state.side_effect = [start, seeded]
        points = np.zeros(3)
        rotation = [0., 0., 0., 1.]
        hint = [.1] * 6
        agent.screen_views(arm, 1, [(points, None, rotation)], set(), 1, approach_seed=hint)
        arm.state.assert_called_with(hint + [.008, .008])
        arm.ik.assert_called_once_with(points, rotation, seeded)
        self.assertIs(arm.plan.call_args.args[0], start)

    def test_recovery_cannot_proceed_with_an_unconfirmed_stem(self):
        agent = HarvestAgent("选红苹果", Path("."))
        agent.recovering = True
        agent.choose = Mock()
        with self.assertRaisesRegex(RuntimeError, "fresh wrist"):
            agent.confirm_view(None, {"wrist": [{"camera_handoff": True, "stem": False}]}, None)
        agent.choose.assert_not_called()

    def test_recovered_target_with_a_blocked_grasp_is_sent_back_for_replanning(self):
        agent = HarvestAgent("选红苹果", Path("."))
        agent.recovering = True
        agent.choose = Mock()
        arm = Mock()
        arm.ik.side_effect = RuntimeError("branch collision")
        wrist = {"camera_handoff": True, "stem": True, "target": [.5, .1, .7]}
        self.assertFalse(agent.confirm_view(arm, {"wrist": [wrist]}, [0., 0., 0., 1.]))
        self.assertEqual(agent.feedback, "recovered_grasp_endpoint_refused")
        self.assertEqual(wrist["endpoint_refusal"], "branch collision")
        agent.choose.assert_not_called()

    def test_shell_collision_blocks_the_same_angle_across_joint_branches(self):
        agent = HarvestAgent("选红苹果", Path("."), mission=True)
        agent.recovering, agent.target, agent.view = True, 1, 247
        arm = Mock()
        arm.ik.side_effect = RuntimeError("orchard_branches contact manipulator_gripper_shell")
        wrist = {"camera_handoff": True, "stem": True, "target": [.5, .1, .7]}
        self.assertFalse(agent.confirm_view(arm, {"wrist": [wrist]}, [0., 0., 0., 1.]))
        self.assertEqual(agent.blocked_angles, {(1, 9)})

    def test_depth_dropout_can_refresh_without_another_arm_motion(self):
        with TemporaryDirectory() as directory:
            agent = HarvestAgent("选红苹果", Path(directory))
            agent.choose = Mock(side_effect=[("select_apple", 1), ("refresh_wrist", None)])
            agent.log = Mock()
            catalog = [(0.4, "front", "fruit")]
            frames = [(np.zeros(3), None, None)]
            metrics = {"panorama": {"candidates": [{"id": 1}], "sectors": []}, "wrist": []}
            attempts = agent.views(Mock(), catalog, None, metrics, Mock(return_value=frames))
            self.assertIsNotNone(next(attempts)[-1])
            agent.feedback = "wrist_depth_unavailable"
            self.assertIsNone(next(attempts)[-1])
            self.assertIn("refresh_wrist", agent.choose.call_args.args[3])

    def test_a_nearby_apple_cannot_take_the_selected_candidate_identity(self):
        agent = HarvestAgent("选红苹果", Path("."))
        agent.target = 1
        metrics = {"panorama": {"candidates": [
            {"id": 1, "center_in_base_m": [.5, 0, .7]}, {"id": 2, "center_in_base_m": [.5, .05, .7]}]}}
        self.assertTrue(agent.matches_target(np.array([.5, .01, .7]), metrics))
        self.assertFalse(agent.matches_target(np.array([.5, .04, .7]), metrics))

    def test_completion_requires_same_fruit_after_egress(self):
        agent = HarvestAgent("选红苹果", Path("."))
        agent.choose = Mock()
        metrics = {
            "agent": {},
            "grip": {"fruit": "apple_1"},
            "detach": {"fruit": "apple_1"},
            "release": {"fruit": "apple_1"},
            "mobile": {"complete": True, "tray_after_exit": {"inside_tray": True, "model": "apple_2"}},
        }
        with self.assertRaisesRegex(RuntimeError, "same fruit"):
            agent.confirm_harvest(None, metrics)
        agent.choose.assert_not_called()
        metrics["mobile"]["tray_after_exit"]["model"] = "apple_1"
        agent.confirm_harvest(None, metrics)
        self.assertEqual([row.args[1] for row in agent.choose.call_args_list], ["released", "basket"])
        self.assertEqual(metrics["agent"]["status"], "verified")

    def test_mission_dispatches_the_route_chosen_by_model(self):
        agent = HarvestAgent("选红苹果", Path("."), mission=True)
        agent.choose = Mock(return_value=("drive_ingress", 2))
        route = {"score": .5, "pose": [0, 0, 0], "extra_clearance_m": .18,
                 "approach": {"arc_length_m": 1.2, "curvature_m_inv": .1,
                              "tracking_reserve_fraction": 1., "terrain": {}},
                 "exit": {"arc_length_m": 1.}}
        another = route | {"score": .6}
        self.assertIs(agent.choose_route([route, another]), another)
        self.assertEqual(agent.route_id, 2)

    def test_mission_requeries_with_same_observation_after_illegal_tool(self):
        with TemporaryDirectory() as directory:
            api = Mock(side_effect=[(tool("drive_ingress", '{"route_id":1}'), "wrong"),
                                    (tool("choose_wrist_plan", '{"plan_id":102}'), "correct")])
            agent = HarvestAgent("选红苹果", Path(directory), mission=True, ask=api)
            result = agent.choose(None, "wrist_plan", {"target_id": 1}, {"choose_wrist_plan": [101, 102]})
            self.assertEqual(result, ("choose_wrist_plan", 102))
            self.assertEqual(api.call_count, 2)
            trace = (Path(directory) / "deepseek_agent.jsonl").read_text().splitlines()
            self.assertEqual(len(trace), 2)
            self.assertIn("agent_action_requery", trace[0])
            self.assertIn("correct", trace[1])
            self.assertEqual(agent.snapshot, 1)

    def test_rule_mode_uses_same_tool_and_local_response(self):
        with TemporaryDirectory() as directory:
            api = Mock()
            agent = HarvestAgent("选红苹果", Path(directory), mission=True, ask=api, rule_baseline=True)
            result = agent.choose(None, "wrist_plan", {"plans": [{"id": 102}, {"id": 101}]},
                                  {"choose_wrist_plan": [102, 101]})
            self.assertEqual(result, ("choose_wrist_plan", 102))
            api.assert_not_called()

    def test_mission_returns_a_receipt_for_each_batched_read_only_probe(self):
        with TemporaryDirectory() as directory:
            probe_one = tool("evaluate_apple", '{"target_id":1}') | {"call_id": "probe-1"}
            probe_two = tool("evaluate_apple", '{"target_id":2}') | {"call_id": "probe-2"}
            api = Mock(side_effect=[([probe_one, probe_two], "provider-id-1"),
                                    (tool("select_apple", '{"target_id":2}'), "provider-id-2")])
            agent = HarvestAgent("先比较两颗红苹果", Path(directory), mission=True, ask=api)
            result = agent.choose(None, "panorama", {"probe_budget": 2}, {"evaluate_apple": [1, 2]})
            self.assertEqual(result, ("evaluate_apple", [1, 2]))
            result = agent.choose(None, "candidate_preflight", {"fruit_preflights": [1, 2]}, {"select_apple": [1, 2]})
            self.assertEqual(result, ("select_apple", 2))
            receipts = [row for row in agent.history if row.get("type") == "function_call_output"]
            self.assertEqual([row["call_id"] for row in receipts], ["probe-1", "probe-2"])
            for receipt in receipts:
                self.assertEqual(json.loads(receipt["output"][0]["text"])["fruit_preflights"], [1, 2])

    def test_mission_rejects_motion_batched_with_a_probe(self):
        with TemporaryDirectory() as directory:
            inspect = tool("evaluate_apple", '{"target_id":1}') | {"call_id": "probe-1"}
            motion = tool("select_apple", '{"target_id":2}')
            api = Mock(return_value=([inspect, motion], "provider-id"))
            agent = HarvestAgent("先比较两颗红苹果", Path(directory), mission=True, ask=api)
            with self.assertRaisesRegex(ValueError, "read-only"):
                agent.choose(None, "panorama", {"probe_budget": 2},
                             {"evaluate_apple": [1, 2], "select_apple": [1, 2]})
            self.assertIsNone(agent.pending)

    def test_mission_uses_the_chosen_verified_delivery(self):
        agent = HarvestAgent("选红苹果", Path("."), mission=True)
        agent.target = 1
        agent.choose = Mock(return_value=("commit_delivery", 2))
        agent.wrist_image = Mock(return_value=Path("wrist.jpg"))
        agent.check_start = Mock()
        path = SimpleNamespace(points=[SimpleNamespace(positions=[0.] * 6)])
        arm = Mock()
        arm.forecast_mission_delivery.return_value = [{"slot": (0., 0., .4)}, {"slot": (0., .04, .4)}]
        fruit = SimpleNamespace(center=np.zeros(3))
        result = agent.select_delivery(arm, {"wrist": [{}]}, path, fruit, np.zeros(3), None, None)
        self.assertEqual(result["slot"], (0., .04, .4))
        self.assertEqual(result["agent_delivery_id"], 2)
        agent.check_start.assert_called_once_with(arm, path)

    def test_mission_can_query_candidate_feasibility_before_moving(self):
        agent = HarvestAgent("选更容易搬运的红苹果", Path("."), mission=True)
        agent.route_id = 1
        agent.choose = Mock(side_effect=[("evaluate_apple", 2), ("select_apple", 2),
                                        ("choose_wrist_plan", 102)])
        agent.log = Mock()
        screened = {102: (np.zeros(3), None, "checked path")}
        agent.screen_wrist_plans = Mock(return_value=(screened, [
            {"id": 102, "delivery_preflight": "passed_at_coarse_geometry"}]))
        metrics = {"panorama": {"candidates": [{"id": 1}, {"id": 2}], "sectors": []}, "wrist": [],
                   "mobile": {"approach": {"position_heading_error": [0., 0.], "trunk_contacts": 0}}}
        arm = Mock()
        attempts = agent.views(arm, [(0., "front", "first"), (0., "front", "second")],
                               None, metrics, Mock(return_value=[(None, None, None)]))
        self.assertEqual(next(attempts)[-1], "checked path")
        agent.screen_wrist_plans.assert_called_once()
        arm.execute.assert_not_called()
        self.assertEqual(metrics["panorama"]["selected_id"], 2)

    def test_scene_scan_can_add_an_apple_when_panorama_was_empty(self):
        agent = HarvestAgent("遮挡时用腕部补看", Path("."), mission=True)
        agent.route_id = 1
        agent.choose = Mock(side_effect=[("inspect_scene", 1), ("select_apple", 1), ("choose_wrist_plan", 101)])
        agent.log = Mock()
        agent.check_start = Mock()
        fruit = SimpleNamespace(center=np.array([.3, .1, .7]))
        arm = Mock()
        report = ({101: (np.zeros(3), None, "pick path")},
                  [{"id": 101, "delivery_preflight": "passed_at_coarse_geometry"}])
        agent.screen_wrist_plans = Mock(return_value=report)
        metrics = {"panorama": {"candidates": [], "sectors": []}, "wrist": [],
                   "mobile": {"approach": {"position_heading_error": [0., 0.], "trunk_contacts": 0}}}
        with (patch("mission_scout.screened_scans", return_value={1: ("front", "scan path")}),
              patch("mission_scout.scene_fruits", return_value=([(.3, "front", fruit)], None, None, 50)),
              patch("mission_scout.save_scanned_apples")):
            attempts = agent.views(arm, [], None, metrics, Mock(return_value=[(None, None, None)]))
            self.assertEqual(next(attempts)[-1], "pick path")
        arm.execute.assert_called_once_with("scan path")
        self.assertEqual(metrics["panorama"]["candidates"][0]["source"], "wrist_rgbd_scout")
        self.assertEqual(metrics["agent"]["scene_scans"], 1)

    def test_newly_scanned_apple_can_be_evaluated_after_initial_probes(self):
        agent = HarvestAgent("搜索遮挡下的红苹果", Path("."), mission=True)
        agent.route_id = 1
        agent.choose = Mock(side_effect=[("evaluate_apple", [1, 2]), ("inspect_scene", 1),
                                        ("evaluate_apple", 3), ("select_apple", 3), ("choose_wrist_plan", 101)])
        agent.log = Mock()
        agent.check_start = Mock()
        arm = Mock()
        fruits = [SimpleNamespace(center=np.array([.3, y, .7])) for y in (.2, .3, .05)]
        report = ({101: (np.zeros(3), None, "pick path")},
                  [{"id": 101, "delivery_preflight": "passed_at_coarse_geometry"}])
        agent.screen_wrist_plans = Mock(side_effect=[({}, []), ({}, []), report])
        metrics = {"panorama": {"candidates": [{"id": i, "center_in_base_m": f.center.tolist()}
                                               for i, f in enumerate(fruits[:2], 1)],
                                "sectors": []}, "wrist": [],
                   "mobile": {"approach": {"position_heading_error": [0., 0.], "trunk_contacts": 0}}}
        with (patch("mission_scout.screened_scans", return_value={1: ("front", "scan path")}),
              patch("mission_scout.scene_fruits", return_value=([(.3, "front", fruits[2])], None, None, 50)),
              patch("mission_scout.save_scanned_apples")):
            attempts = agent.views(arm, [(.3, "front", f) for f in fruits[:2]], None,
                                   metrics, Mock(return_value=[(None, None, None)]))
            self.assertEqual(next(attempts)[-1], "pick path")
        options_after_scan = agent.choose.call_args_list[2].args[3]
        self.assertEqual(options_after_scan["evaluate_apple"], [3])
        self.assertEqual(metrics["panorama"]["selected_id"], 3)

    def test_failed_wrist_observation_can_recover_with_a_newly_scanned_target(self):
        agent = HarvestAgent("搜索遮挡下的红苹果", Path("."), mission=True)
        agent.route_id = 1
        agent.choose = Mock(side_effect=[("select_apple", 1), ("inspect_scene", 1), ("select_apple", 2)])
        agent.log = Mock()
        agent.check_start = Mock()
        agent.screen_views = Mock(return_value={})
        agent.first_wrist = Mock(side_effect=[({101: (np.zeros(3), None, "first")}, 101),
                                              ({101: (np.zeros(3), None, "new")}, 101)])
        arm = Mock()
        first, found = [SimpleNamespace(center=np.array([.3, y, .7])) for y in (.24, .05)]
        metrics = {"panorama": {"candidates": [{"id": 1, "center_in_base_m": first.center.tolist()}],
                                "sectors": []}, "wrist": [],
                   "mobile": {"approach": {"position_heading_error": [0., 0.], "trunk_contacts": 0}}}
        with (patch("mission_scout.screened_scans", return_value={1: ("front", "scan path")}),
              patch("mission_scout.scene_fruits", return_value=([(.3, "front", found)], None, None, 50)),
              patch("mission_scout.save_scanned_apples")):
            attempts = agent.views(arm, [(.3, "front", first)], None, metrics,
                                   Mock(return_value=[(None, None, None)]))
            self.assertEqual(next(attempts)[-1], "first")
            agent.feedback = "stem_not_visible"
            self.assertEqual(next(attempts)[-1], "new")
        arm.execute.assert_called_once_with("scan path")
        self.assertEqual(metrics["agent"]["targets"], [1, 2])

    def test_mission_searches_a_new_approach_angle_when_first_angle_cannot_deliver(self):
        agent = HarvestAgent("选红苹果", Path("."), mission=True)
        arm = Mock()
        arm.state.return_value = SimpleNamespace(joint_state=SimpleNamespace(position=[0.] * 8))
        arm.plant.solve.side_effect = [RuntimeError("measured point unavailable"), np.zeros(6)]
        arm.forecast_transfer.return_value = {"joint_lift_turn_rad": .5}
        arm.plan.side_effect = ["scout only", "verified angle"]
        axis = np.array([0., 0., 1.])
        frame = (np.array([.4, .1, .6]), np.array([1., 0., 0.]), [0., 0., 0., 1.])
        with patch("mission_planning.branch_goals", return_value=[np.zeros(6)]):
            offered, cards = agent.screen_wrist_plans(arm, 1, SimpleNamespace(center=np.zeros(3)),
                                                    axis, [frame, frame], set())
        self.assertEqual(cards[0]["angle_index"], 1)
        self.assertEqual(offered[cards[0]["id"]][-1], "verified angle")
        arm.execute.assert_not_called()

    def test_only_the_actually_attempted_departure_becomes_route_evidence(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "result.json").write_text(json.dumps({
                "physical_can": False, "error": "Steering prediction leaves the protected map clearance"}))
            (folder / "mobile_plan.json").write_text(json.dumps({
                "registered_station": "background_709", "route": {"pose": [1., 2., .4]}}))
            (folder / "drive_exit_odometry.json").write_text(json.dumps({"samples": [[0, 0]], "trunk_contacts": []}))
            (folder / "deepseek_agent.jsonl").write_text(json.dumps({
                "tool": "drive_egress", "value": 2, "observation": {"exit_routes": [
                    {"id": 1, "curvature_m_inv": .1}, {"id": 2, "curvature_m_inv": .2}]}}))
            report = failed_exit_lanes([folder])
            self.assertEqual([(row["site"], row["park"], row["curvature"]) for row in report],
                             [("background_709", [1., 2., .4], .2)])

    def test_grasp_recovery_only_uses_a_depth_supported_offset(self):
        agent = HarvestAgent("选红苹果", Path("."), mission=True, stem_drop=.010)
        agent.select_delivery = Mock(return_value={"agent_delivery_id": 1})
        arm = Mock()
        path = SimpleNamespace(points=[SimpleNamespace(positions=[0.] * 6)])
        arm.cartesian.side_effect = [RuntimeError("nominal grasp unavailable"), path]
        arm.forecast_mission_delivery.return_value = [{"checked_with_moveit": True}]
        fruit = SimpleNamespace(center=np.zeros(3), radius=.032)
        point = np.array([0., 0., .060])
        axis = np.array([0., 0., 1.])
        supported = point - .008 * axis
        verify = Mock(side_effect=[None, (supported, axis, 30)])
        metrics = {}
        chosen, physical_point, _, _ = agent.plan_precise_grasp(
            arm, metrics, fruit, point, axis, None, None, verify, Mock())
        self.assertIs(chosen, path)
        self.assertTrue(np.allclose(physical_point, supported))
        self.assertEqual(metrics["grasp_point_selection"]["offset_m"], .008)

    def test_mission_cannot_depart_before_stow_and_basket_validation(self):
        agent = HarvestAgent("选红苹果", Path("."), mission=True)
        agent.route_id = 1
        agent.choose = Mock(return_value=("drive_egress", 2))
        with self.assertRaisesRegex(RuntimeError, "stowed"):
            agent.authorize_departure(None, {"phase": "released"}, [{"id": 1}, {"id": 2}])
        agent.choose.assert_not_called()
        selected = agent.authorize_departure(None, {"phase": "tray_and_stow_verified",
                                                    "tray_after_stow": {"inside_tray": True}},
                                             [{"id": 1}, {"id": 2}])
        self.assertEqual(selected, 2)
        self.assertEqual(agent.choose.call_args.args[3], {"drive_egress": [1, 2]})


if __name__ == "__main__":
    unittest.main()
