import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from action_msgs.msg import GoalInfo, GoalStatus
from builtin_interfaces.msg import Time
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml
from unique_identifier_msgs.msg import UUID

from agribot_hil_apple.manual_orchard_fruit import LocalFruitActivation, physical_fruit
from agribot_hil_apple.manual_orchard_scene import configured_world, drive_geometry, swept_footprint
from agribot_hil_apple.independent_orchard import IndependentOrchardHarvester, grip_end
from agribot_hil_apple.orbot_manual_route import HarvestRouteGuard, RouteArrivals, harvest_stop, try_pick, waypoints_reached
from agribot_hil_apple.arm_preflight import FINGERS, JOINTS, STOW
from agribot_hil_apple.orchard_rehang import SCHEMA, apply_rehang


SINGLE = "navigate_to_pose"
THROUGH = "navigate_through_poses"
FOLLOW = "follow_waypoints"


def status(goal, state, timestamp):
    return GoalStatus(goal_info=GoalInfo(goal_id=UUID(uuid=[goal] * 16),
                                        stamp=Time(sec=timestamp)), status=state)


def send(route, source, goal, state, timestamp):
    route.observe(source, [status(goal, state, timestamp)])


def test_follow_waypoints_intermediate_success_cannot_trigger_pick():
    router = RouteArrivals()
    send(router, FOLLOW, 1, GoalStatus.STATUS_EXECUTING, 1)
    send(router, SINGLE, 2, GoalStatus.STATUS_EXECUTING, 2)
    send(router, SINGLE, 2, GoalStatus.STATUS_SUCCEEDED, 2)
    send(router, SINGLE, 3, GoalStatus.STATUS_EXECUTING, 3)
    send(router, SINGLE, 3, GoalStatus.STATUS_SUCCEEDED, 3)
    assert router.take() is None
    send(router, FOLLOW, 1, GoalStatus.STATUS_SUCCEEDED, 1)
    assert router.take()[0] == (FOLLOW, bytes([1] * 16))
    send(router, FOLLOW, 1, GoalStatus.STATUS_SUCCEEDED, 1)
    assert router.take() is None


def test_retained_terminal_cancel_and_navigation_failure_are_not_arrivals():
    router = RouteArrivals()
    send(router, THROUGH, 1, GoalStatus.STATUS_SUCCEEDED, 1)
    assert router.take() is None
    send(router, THROUGH, 2, GoalStatus.STATUS_EXECUTING, 2)
    send(router, THROUGH, 2, GoalStatus.STATUS_CANCELING, 2)
    send(router, THROUGH, 2, GoalStatus.STATUS_CANCELED, 2)
    send(router, THROUGH, 3, GoalStatus.STATUS_EXECUTING, 3)
    send(router, THROUGH, 3, GoalStatus.STATUS_ABORTED, 3)
    assert router.take() is None


def test_new_route_replaces_an_unconsumed_arrival_and_single_goal_works():
    router = RouteArrivals()
    send(router, THROUGH, 1, GoalStatus.STATUS_EXECUTING, 1)
    send(router, THROUGH, 1, GoalStatus.STATUS_SUCCEEDED, 1)
    send(router, SINGLE, 2, GoalStatus.STATUS_EXECUTING, 2)
    assert router.take() is None
    send(router, SINGLE, 2, GoalStatus.STATUS_SUCCEEDED, 2)
    assert router.take()[0] == (SINGLE, bytes([2] * 16))


def test_rviz_route_is_canceled_during_harvest_and_can_be_resubmitted_after_stow():
    calls = []
    arm = SimpleNamespace(parking_engaged=True, report={}, event=lambda *_, **__: None,
                         create_client=lambda _, service: SimpleNamespace(
                             service_is_ready=lambda: True,
                             call_async=lambda request: calls.append((service, bytes(request.goal_info.goal_id.uuid)))))
    routes = RouteArrivals()
    guard = HarvestRouteGuard(arm, routes)
    guard.observe(FOLLOW, [status(1, GoalStatus.STATUS_ACCEPTED, 1)])
    guard.observe(FOLLOW, [status(1, GoalStatus.STATUS_EXECUTING, 1)])
    guard.observe(FOLLOW, [status(1, GoalStatus.STATUS_SUCCEEDED, 1)])
    assert calls == [("/follow_waypoints/_action/cancel_goal", bytes([1] * 16))]
    assert routes.take() is None
    arm.parking_engaged = False
    guard.observe(FOLLOW, [status(2, GoalStatus.STATUS_EXECUTING, 2)])
    guard.observe(FOLLOW, [status(2, GoalStatus.STATUS_SUCCEEDED, 2)])
    assert routes.take()[0] == (FOLLOW, bytes([2] * 16))
    assert len(calls) == 1


def test_follow_waypoints_success_with_a_missed_endpoint_does_not_arm():
    def response(missed):
        return SimpleNamespace(call=lambda *_, **__: SimpleNamespace(
            status=GoalStatus.STATUS_SUCCEEDED, result=SimpleNamespace(missed_waypoints=missed)))
    assert not waypoints_reached(response([2]), bytes([5] * 16))
    assert waypoints_reached(response([]), bytes([5] * 16))


def test_scout_refusal_can_try_another_fruit_but_only_one_execution():
    trial = pytest.importorskip("camera_trial")
    seen = []

    def choose(arm, fruit, up, attempt):
        seen.append((fruit, attempt))
        return [] if fruit == 1 else ["screened", "must not be executed"]

    frames = trial.bounded_scouts(choose, 3)
    assert list(frames(None, 1, None)) == []
    assert list(frames(None, 2, None)) == ["screened"]
    assert list(frames(None, 3, None)) == []
    assert seen == [(1, 1), (2, 2)]
    frames = trial.bounded_scouts(choose, 1)
    assert list(frames(None, 1, None)) == []
    assert list(frames(None, 2, None)) == []


def test_occluded_stem_only_uses_two_checked_observation_views(tmp_path, monkeypatch):
    ranking = pytest.importorskip("grasp_ranking")
    from experiments.orbot_baseline import run as robot

    log, visited = [], []
    arm = SimpleNamespace(state=lambda: "state", plan=lambda start, goal: goal,
                          ik=lambda p, q, start: p, execute=visited.append,
                          fresh_wrist=lambda: (np.zeros((2, 2, 3)), np.zeros((2, 2)), 1))
    monkeypatch.setattr(robot, "tool_pose", lambda arm: (np.zeros(3), Rotation.identity()))
    monkeypatch.setattr(robot, "apples", lambda *a, **kw: [])
    monkeypatch.setattr(robot, "stem", lambda *a: None)
    baseline = lambda *a: [(i, None, None) for i in range(6)]
    fruit = SimpleNamespace(center=np.zeros(3))
    frames = ranking.choose(arm, fruit, [0, 0, 1], baseline, tmp_path, log.append, 1,
                            screened_only=True, max_scout_views=2)
    assert not list(frames)
    assert visited == [0, 1]
    assert [row["event"] for row in log] == ["scout_view_refused", "scout_view_refused", "no_execution"]
    assert (tmp_path / "scout_1_view2.npz").is_file()


def test_loaded_oblique_carry_adds_attitudes_without_increasing_the_limit():
    transfer = pytest.importorskip("tray_transfer")
    baseline = transfer.tray_rotations(.42, oblique=False)
    expanded = transfer.tray_rotations(.42, oblique=True)
    assert len(baseline) == 4
    assert expanded[:4] == baseline
    assert any(roll and yaw for roll, _, yaw in expanded)
    assert all(math.hypot(*axis) <= .42 for axis in expanded)


def test_stop_rescans_after_success_and_ends_on_an_empty_view(tmp_path):
    outcomes = iter(["apple_1", "apple_2", None])
    calls, events = [], []

    def pick(directory, mesh):
        calls.append((directory.name, mesh))
        return next(outcomes)

    arm = SimpleNamespace(report={}, harvest_visible=pick,
                          event=lambda name, **data: events.append((name, data)))
    harvest_stop(arm, "wood", SimpleNamespace(version=2), 2, tmp_path)
    assert calls == [("pickup", "wood"), ("pickup_2", "wood"), ("pickup_3", "wood")]
    assert events == [("manual_stop_harvested", {"fruit": ["apple_1", "apple_2"], "count": 2})]


def test_stop_finishes_the_current_pick_but_does_not_restart_on_a_new_route(tmp_path):
    route = SimpleNamespace(version=1)
    calls = []

    def pick(directory, _):
        calls.append(directory.name)
        route.version += 1
        return "apple_1"

    arm = SimpleNamespace(report={}, harvest_visible=pick, event=lambda *a, **kw: None)
    harvest_stop(arm, None, route, 1, tmp_path)
    assert calls == ["pickup"]


def test_grip_end_ignores_another_fruit_earlier_events_and_unfinished_records(tmp_path):
    trace = tmp_path / "trace.jsonl"
    grip = {"fruit": "apple_1", "sim_s": 10.}
    old = {"event": "opened_grip", "fruit": "apple_1", "sim_s": 9.}
    other = {"event": "opened_grip", "fruit": "apple_2", "sim_s": 12.}
    future = {"event": "grip_slipped", "fruit": "apple_1", "sim_s": 13.}
    rows = "\n".join(map(json.dumps, (old, other, future)))
    trace.write_text(rows)
    assert grip_end(trace, grip) is None
    trace.write_text(rows + "\n")
    assert grip_end(trace, grip) == future


def test_transit_requires_stow_feedback_after_restraint():
    arm = SimpleNamespace(report={}, joints=dict(zip(JOINTS + FINGERS, STOW)),
                          wait_observation=lambda: None)
    arm.stow = lambda: arm.joints.update(dict(zip(JOINTS, STOW)))
    arm.fingers = lambda opening: arm.joints.update(dict.fromkeys(FINGERS, opening))
    arm.transit_hold = lambda _: arm.joints.update({JOINTS[0]: float("nan")})
    with pytest.raises(RuntimeError, match="remain stowed"):
        IndependentOrchardHarvester.prepare_for_transit(arm)
    arm.report["held_fruit"] = "apple_1"
    with pytest.raises(RuntimeError, match="unverified fruit custody"):
        IndependentOrchardHarvester.prepare_for_transit(arm)


def test_ranked_pregrasp_refuses_a_stale_start_and_cannot_be_reused():
    q = [0., 0., 0., 1.]
    p = [.5, -.1, .4]
    path = SimpleNamespace(points=[SimpleNamespace(positions=STOW[:6])])
    arm = SimpleNamespace(joints=dict(zip(JOINTS, STOW)), wait_observation=lambda: None)
    IndependentOrchardHarvester.remember_ranked_pregrasp(arm, p, q, path)
    assert IndependentOrchardHarvester.take_ranked_pregrasp(arm, p, q) is path
    with pytest.raises(RuntimeError, match="No matching checked pregrasp"):
        IndependentOrchardHarvester.take_ranked_pregrasp(arm, p, q)
    IndependentOrchardHarvester.remember_ranked_pregrasp(arm, p, q, path)
    arm.joints[JOINTS[0]] = .02
    with pytest.raises(RuntimeError, match="state changed"):
        IndependentOrchardHarvester.take_ranked_pregrasp(arm, p, q)


@pytest.mark.parametrize("held", [None, "apple_2"])
def test_stop_keeps_verified_cargo_even_if_later_pick_fails(tmp_path, held):
    events, releases = [], []
    arm = SimpleNamespace(parking_engaged=False, report={}, wait_observation=lambda: {"base_in_world": []},
                          event=lambda name, **data: events.append((name, data)),
                          transit_hold=lambda _: None, prepare_for_transit=lambda: releases.append("stow"))

    def park(engage):
        arm.parking_engaged = engage
        if not engage:
            releases.append("unlock")

    def pick(output, _mesh):
        if output.name == "pickup":
            return "apple_1"
        if held:
            arm.report["held_fruit"] = held
        raise RuntimeError("later pick failed")

    arm.harvest_visible, arm.parking_fixture = pick, park
    try_pick(arm, SimpleNamespace(save_near=lambda *_: None),
             SimpleNamespace(activate_near=lambda *_: (2, 1)), SimpleNamespace(version=2),
             (SINGLE, bytes([1] * 16)), 2, tmp_path)
    assert ("manual_stop_harvested", {"fruit": ["apple_1"], "count": 1}) in events
    assert releases == (["stow", "unlock"] if held is None else [])
    assert arm.parking_engaged == bool(held)


def test_rehang_keeps_a_real_stem_and_rejects_overlaps_atomically():
    world = ET.fromstring("""<world><model name="orchard_background_apples"><link>
      <visual name="background_1_apple"><pose>0 0 .75 0 0 0</pose></visual>
      <visual name="background_1_stem"><pose>0 0 .77 0 0 0</pose></visual>
      <visual name="background_2_apple"><pose>.30 0 .75 0 0 0</pose></visual>
      <visual name="background_2_stem"><pose>.30 0 .77 0 0 0</pose></visual>
    </link></model></world>""")
    move = {"site": "background_1", "from_socket": [0., 0., .75], "branch": [.28, 0., .79]}
    original = ET.tostring(world)
    with pytest.raises(ValueError, match="overlap"):
        apply_rehang(world, {"schema": SCHEMA, "moves": [move]})
    assert ET.tostring(world) == original
    move["branch"] = [.13, 0., .79]
    assert apply_rehang(world, {"schema": SCHEMA, "moves": [move]}) == 1
    assert world.findtext(".//visual[@name='background_1_apple']/pose") == "0.13 0 0.75 0 0 0"
    assert world.findtext(".//visual[@name='background_1_stem']/pose") == "0.13 0 0.77 0 0 0"
    assert world.findtext(".//visual[@name='background_2_apple']/pose") == ".30 0 .75 0 0 0"


@pytest.fixture
def manual_world(tmp_path):
    root = Path(__file__).resolve().parents[4]
    pytest.importorskip("camera_trial")
    source = Path(os.environ.get("AGRIBOT_HIL_SCENE_ROOT", root / ".local/hil/runtime/ackermann_apple"))
    if not (source / "world.sdf").is_file():
        pytest.skip("The test needs the materialized original orchard assets")
    vehicle = root / "ros2_ws/src/agribot_vehicle_description/generated/ackermann_current/models/ackermann_current.sdf"
    published = ET.parse(source / "vehicle.urdf")
    for number in (1, 2):
        finger = published.find(f"link[@name='manipulator_finger{number}']")
        for collision in finger.findall("collision"):
            finger.remove(collision)
    published.write(tmp_path / "original_navigation.urdf")
    return configured_world(source, tmp_path, vehicle, [2., 36., .13, 0.],
                            published_urdf=tmp_path / "original_navigation.urdf",
                            fixed_parking=Path("/test/collection_fixed_parking.so")), vehicle


def test_manual_harvest_world_retains_the_ordinary_navigation_drive(manual_world):
    world, vehicle = manual_world
    model = ET.parse(world).find("world/model[@name='hil_ackermann']")
    drive = "plugin[@name='ackermann_drive']/cmd_vel_topic"
    assert model.findtext(drive) == ET.parse(vehicle).findtext("model/" + drive) == "/nav2/cmd_vel"
    assert model.findtext("pose") == "2.0 36.0 0.13 0 0 0.0"
    assert model.find("link[@name='manipulator_finger1']/collision[@name='stem_soft_pad_collision']") is not None
    finger = "link[@name='manipulator_finger1']/collision[@name='stem_soft_pad_collision']/geometry/box"
    assert model.findtext(finger + "/size") == "0.01 0.007 0.012"
    params = yaml.safe_load((world.parent / "rdk/arm_moveit.yaml").read_text())["/**"]["ros__parameters"]
    assert ET.fromstring(params["robot_description"]).find(finger).get("size") == "0.01 0.007 0.012"
    assert ET.parse(world.parent / "navigation.urdf").find(finger).get("size") == "0.01 0.007 0.012"
    assert json.loads((world.parent / "fruit_fill.json").read_text())["textured_apple_visuals"] == 1016
    assert float(model.findtext("link[@name='base_link']/sensor[@name='orbot_overview_1']/pose").split()[-1]) == -.32
    assert model.find("link[@name='manipulator_gripper_shell']/sensor[@name='wrist']") is not None
    drive, radius, inner = drive_geometry(model)
    assert radius == pytest.approx(1.063, abs=.003)
    assert drive.findtext("max_steering_angle") == "0.46"
    assert float(model.findtext("joint[@name='front_left_steering_joint']/axis/limit/upper")) == pytest.approx(inner)
    assert ET.parse(world).find("world/gui/plugin[@name='orchard_route']") is None

    geometry = json.loads((vehicle.parents[1] / "vehicle_config.json").read_text())["geometry"]
    old = [[.755, .486], [.755, -.486], [-.228, -.486], [-.228, .486]]
    new = swept_footprint(old, geometry, inner)
    assert [x for x, _ in new] == [x for x, _ in old]
    for angle in (0., inner / 2, inner):
        edge = .295 + .1275 * math.sin(angle) + .04072 * math.cos(angle)
        assert min(abs(y) for _, y in new) >= edge + .059
    assert max(abs(y) for _, y in new) < .486


def test_every_original_apple_keeps_its_pose_and_can_be_activated(manual_world):
    world, _ = manual_world
    activator = LocalFruitActivation(world)
    assert len(activator.fruits) == 1009
    new_names = set()
    for fruit in activator.fruits.values():
        model = physical_fruit(activator.template, fruit)
        assert model.findtext("pose") == fruit.apple.findtext("pose")
        assert model.findtext("link/visual[@name='scanned_apple']/geometry/mesh/uri").endswith(
            "/shaded_fruit/textured_stem_up.dae")
        assert model.find("link/collision") is not None
        new_names.add(model.get("name"))
    assert len(new_names) == 1009
    assert not new_names.intersection(node.get("name") for node in ET.parse(world).findall("world/model"))


def test_turning_two_rounds_does_not_respawn_fruit(manual_world, monkeypatch):
    world, _ = manual_world
    activator = LocalFruitActivation(world)
    spawned, deleted = [], []
    monkeypatch.setattr(activator, "spawn", lambda _, model: spawned.append(model.get("name")))
    monkeypatch.setattr(activator, "delete", lambda _, name: deleted.append(name))
    monkeypatch.setattr(activator, "wait_anchors", lambda *_: None)
    first_near, first_new = activator.activate_near(None, (15.55, 34.89))
    assert first_near == first_new and first_new > 0
    first_state = spawned[:], deleted[:]
    assert activator.activate_near(None, (15.55, 34.89)) == (first_near, 0)
    assert (spawned, deleted) == first_state
    assert activator.activate_near(None, (12.23, 34.76))[1] > 0
    assert len(spawned) == len(set(spawned))
