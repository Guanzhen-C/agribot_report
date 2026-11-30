"""Private MoveIt lookahead. It never publishes control commands."""

from contextlib import contextmanager
import math

from moveit_msgs.msg import AttachedCollisionObject, PlanningSceneComponents as Components
from moveit_msgs.srv import GetPlanningScene
from scipy.spatial.transform import Rotation

from agribot_hil_apple.arm_preflight import JOINTS, STOW
from .chain_oracle import ChainChecks, GRIPPER, NoPlan, mark_remove, state
from .collect import read


MAX_STATIONS = 6
STOW_SPACING_M = .075


def read_scene(arm, flags):
    request = GetPlanningScene.Request(components=Components(components=flags))
    return arm.call("/get_planning_scene", GetPlanningScene, request).scene


@contextmanager
def private_probe(arm, observation, model):
    original = read_scene(arm, Components.WORLD_OBJECT_GEOMETRY | Components.ALLOWED_COLLISION_MATRIX |
                          Components.ROBOT_STATE_ATTACHED_OBJECTS)
    if original.robot_state.attached_collision_objects:
        raise RuntimeError("Cannot evaluate a hypothetical station with an attached payload")
    mesh = read(arm.scenario / "arm_environment.json")
    fruits = [dict(site=f["model"], stem_m=f.get("socket_to_branch_m", .04),
                   socket_pose=[*f["socket_in_world"], *Rotation.from_quat(f["orientation_in_world"]).as_euler("xyz")])
              for f in observation["fruits"]]
    checks = ChainChecks(arm.call, ik_sec=.32, plan_sec=.75)
    checks.acm, checks.start = original.allowed_collision_matrix, arm.state()
    temporary = {"orchard_branches", "research_deposited", *(f["site"] for f in fruits)}

    def configure(pose):
        checks.configure(pose, mesh["vertices_in_world"], mesh["triangles"], fruits, model)

    try:
        yield checks, configure
    finally:
        # No hypothetical collision objects or payload privileges may leak into live control.
        current = read_scene(arm, Components.ROBOT_STATE_ATTACHED_OBJECTS)
        attachments = [AttachedCollisionObject(link_name=GRIPPER, object=mark_remove(obj.object.id))
                       for obj in current.robot_state.attached_collision_objects if obj.object.id in temporary]
        if attachments:
            checks.apply(attachments=attachments)
        current = read_scene(arm, Components.WORLD_OBJECT_NAMES)
        current_ids = {obj.id for obj in current.world.collision_objects}
        original_ids = {obj.id for obj in original.world.collision_objects}
        removals = sorted((temporary & current_ids)-original_ids)
        checks.apply(world=[*original.world.collision_objects, *(mark_remove(n) for n in removals)],
                     acm=original.allowed_collision_matrix)
        arm.event("repark_planning_scene_restored", removed_temporary_objects=removals)


def sampled_stow(checks, configure, start, target, *, include_endpoint):
    count = max(1, math.ceil(math.dist(start[:2], target[:2])/STOW_SPACING_M))
    rows = []
    for index in range(count+int(include_endpoint)):
        fraction = index/count
        pose = [start[i]+fraction*(target[i]-start[i]) for i in range(2)]+start[2:]
        configure(pose)
        rows.append(dict(fraction=fraction, valid=checks.start_valid, contacts=checks.start_contacts))
        if not checks.start_valid:
            break
    return rows


def screen_observation_drive(arm, observation, target):
    """Only check stowed clearance; there is no authorized fruit or grasp yet."""
    start = observation["base_in_world"]
    count = len(JOINTS)
    if any(abs(value-expected) > .02 for value, expected in
           zip(arm.state().joint_state.position[:count], STOW[:count], strict=True)):
        raise RuntimeError("Active observation requires a measured stowed arm")
    with private_probe(arm, observation, None) as (checks, configure):
        result = sampled_stow(checks, configure, start, target, include_endpoint=True)
    arm.event("observation_stowed_strip_checked", target=target, states=result)
    return all(row["valid"] for row in result)


def choose_transit_fold(arm, observation, target, library):
    """Select and plan a measured parked-to-fold transition before enabling drive."""
    measured = arm.state()
    now = list(measured.joint_state.position)
    pose = observation["base_in_world"]
    alternatives = [("hold_current", measured)]
    alternatives.extend((row["id"], state([*row["q"], *now[-2:]])) for row in library
                        if math.dist(row["q"], now[:len(JOINTS)]) > .015)
    survivors, history = list(alternatives), []
    count = max(1, math.ceil(math.dist(pose[:2], target[:2])/STOW_SPACING_M))
    selected = None
    with private_probe(arm, observation, None) as (checks, configure):
        for index in range(count+1):
            ratio = index/count
            hypothetical = [pose[i]+ratio*(target[i]-pose[i]) for i in range(2)]+pose[2:]
            configure(hypothetical)
            clear = []
            denied = {}
            for name, joints in survivors:
                valid = checks.valid(joints)
                if valid.valid:
                    clear.append((name, joints))
                else:
                    denied[name] = [(c.contact_body_1, c.contact_body_2) for c in valid.contacts]
            history.append(dict(fraction=ratio, failed=denied))
            survivors = clear
            if not survivors:
                break
        if survivors:
            configure(pose)
            if checks.valid(measured).valid:
                for name, joints in survivors:
                    try:
                        trajectory = checks.trajectory(measured, joints) if name != "hold_current" else None
                    except NoPlan as error:
                        history.append(dict(posture=name, transition_rejected=str(error)))
                        continue
                    selected = name, list(joints.joint_state.position[:len(JOINTS)]), trajectory
                    break
    arm.event("compact_transit_screen", target=target, checks=history,
              selected=None if selected is None else selected[0])
    return selected


def screen_stations(arm, observation, stations, model, angles):
    """Find one candidate with stowed transit and all four planning stages."""
    eligible = [r for r in stations if r["map_clear"] and r["optically_plausible"]][:MAX_STATIONS]
    if not eligible:
        return None
    base = observation["base_in_world"]
    with private_probe(arm, observation, model) as (checks, configure):
        for row in eligible:
            target = row["predicted_base"]
            configure(target)
            errors = checks.start_contacts
            attempts = []
            if checks.start_valid:
                hints = checks.screen_approaches(angles)
                order = sorted(range(len(angles)), key=lambda i: hints[i]["error"] is not None)
                for i in order:
                    result = checks.check(*angles[i])
                    attempts.append(dict(angle=angles[i], **result))
                    if result["labels"] == [1, 1, 1, 1]:
                        break
            full = bool(attempts and attempts[-1]["labels"] == [1, 1, 1, 1])
            intermediate = (sampled_stow(checks, configure, base, target, include_endpoint=False)
                            if full and row["travel_m"] > 0 else [])
            clear = full and all(step["valid"] for step in intermediate)
            arm.event("repark_station_checked", model=model, target=row["target"], angles=attempts, endpoint_contacts=errors,
                      stowed_transit=intermediate, full_chain=full, authorized=clear)
            if clear:
                return row["target"], attempts[-1]["angle"]
    return None
