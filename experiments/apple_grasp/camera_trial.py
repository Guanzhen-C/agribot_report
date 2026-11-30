"""One-stop RGB-D observation or harvest using the established OrBot runtime."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
import math
from pathlib import Path
import time
from unittest.mock import patch
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from experiments.orbot_baseline import run as robot
import grasp_ranking
from shadow_detector import find_shadow_fruit, saturated_red
from slim_jaws import stage as stage_slim_jaws
import soft_contact
from tray_transfer import carry_without_replanning, certify_forecast, forecast_options, forecast_transfer, pitched_tray


RANKED_RIGHT_YAW = -.32
RANKED_STEM_DROP = .010


def fruit_fill(world_path):
    """Adjust the embedded mesh material; an SDF material would replace the texture."""
    world = ET.parse(world_path)
    assets = world_path.parent / "shaded_fruit"
    assets.mkdir()
    copies = {}
    count = 0
    for mesh_uri in world.findall(".//visual/geometry/mesh/uri"):
        uri = mesh_uri.text or ""
        if "ycb_apple/" not in uri or not uri.endswith(("/background_stem_up.dae", "/textured_stem_up.dae")):
            continue
        if uri not in copies:
            source = Path(unquote(urlsplit(uri).path))
            doc = ET.parse(source)
            ns = doc.getroot().tag.partition("}")[0][1:]
            ET.register_namespace("", ns)
            grain = 0
            for shade in doc.findall(".//{*}profile_COMMON/{*}technique/*"):
                if shade.find("{*}diffuse/{*}texture") is None:
                    continue
                for channel, rgba in (("ambient", ".55 .55 .55 1"), ("emission", ".12 .12 .12 1")):
                    material = shade.find(f"{{*}}{channel}")
                    if material is None:
                        material = ET.Element(f"{{{ns}}}{channel}")
                        shade.insert(0, material)
                    color = material.find("{*}color")
                    if color is None:
                        color = ET.SubElement(material, f"{{{ns}}}color")
                    color.text = rgba
                grain += 1
            if not grain:
                raise ValueError(f"No diffuse fruit texture in {source}")
            for elem in doc.findall(".//{*}library_images/{*}image/{*}init_from"):
                texture = source.parent / (elem.text or "")
                if not texture.is_file():
                    raise ValueError(f"Missing original fruit texture {texture}")
                link = assets / texture.name
                if not link.exists():
                    link.symlink_to(texture)
                elem.text = link.name
            replacement = assets / source.name
            doc.write(replacement, encoding="utf-8", xml_declaration=True)
            copies[uri] = replacement.as_uri()
        mesh_uri.text = copies[uri]
        count += 1
    if not count:
        raise ValueError("No textured orchard fruit visuals were found")
    world.write(world_path, encoding="utf-8")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bench", "fixed-plugin", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--layout", type=lambda value: Path(value).resolve())
    parser.add_argument("--right-yaw", type=float, default=RANKED_RIGHT_YAW)
    parser.add_argument("--park-rank", type=int, default=0)
    parser.add_argument("--shadow-fallback", action="store_true")
    parser.add_argument("--pick", action="store_true", help="Run the full harvest in private simulation")
    parser.add_argument("--record-episode", action="store_true",
                        help="Record a parked visual demonstration with loaded-transfer screening")
    parser.add_argument("--record-overview", choices=("left", "right"), default="right")
    parser.add_argument("--policy-fit", type=lambda value: Path(value).resolve(),
                        help="Evaluate the registered VLA in the parked simulator")
    parser.add_argument("--policy-chunks", type=int, default=96)
    parser.add_argument("--recover-from-policy", action="store_true",
                        help="Record expert recovery from a safe prefix of the model rollout")
    parser.add_argument("--recover-if-policy-stops", action="store_true",
                        help="Use live RGB-D recovery if the simulated policy stops before contact")
    parser.add_argument("--wide-wrist-scout", action="store_true",
                        help="Try additional collision-checked wrist viewpoints")
    parser.add_argument("--reference-view", action="store_true",
                        help="Try the previously verified approach direction as an initial wrist view")
    parser.add_argument("--stem-drop-m", type=float, default=0.,
                        help="Offset the grip down the visually tracked stem, up to 18 mm")
    parser.add_argument("--diagnose-ik", action="store_true", help="Log terminal IK when a Cartesian path is refused")
    parser.add_argument("--adaptive-carry", action="store_true", help="Try bounded pitch if the nominal tray path fails")
    parser.add_argument("--gui", action="store_true", help="Open the local Gazebo viewer")
    parser.add_argument("--gui-preview-sec", type=float, default=0.)
    parser.add_argument("--gui-hold-sec", type=float, default=0.)
    parser.add_argument("--fruit-fill", action="store_true", help="Keep shaded fruit visibly red")
    parser.add_argument("--soft-contact", action="store_true", help="Certify shallow terminal pad contact in simulation")
    parser.add_argument("--slim-jaws", action="store_true", help="Install the matched gripper in the private scene")
    parser.add_argument("--jaw-extension-mm", choices=(5, 10), type=int,
                        help="Install tapered jaws with a calibrated 5 or 10 mm TCP extension")
    parser.add_argument("--tray-hint", type=float, nargs=6, action="append", default=[],
                        help="Try a witnessed release pose first, then verify a fresh MoveIt trajectory")
    parser.add_argument("--carry-speed-m-s", type=float, help="Lower the loaded transfer speed limit")
    parser.add_argument("--finger-damping", type=float, help="Add velocity damping while the simulated fingers grip")
    parser.add_argument("--approach-hint", type=float, nargs=2,
                        help="Try a witnessed azimuth and elevation with the current RGB-D measurements")
    parser.add_argument("--approach-joints", type=float, nargs=6,
                        help="Seed the first grasp pose with a witnessed six-joint configuration")
    parser.add_argument("--rank-angles", action="store_true", help="Scout once, then screen full approaches before moving")
    parser.add_argument("--mobile", action="store_true", help="Drive into and out of the harvest station")
    parser.add_argument("--mobile-exit-distance", type=float, help="Stop earlier within the screened reverse lane")
    parser.add_argument("--panorama", action="store_true", help="Use central panoramic RGB to find fruit during mobile ingress")
    parser.add_argument("--deepseek-task", help="Select a verified panorama candidate with a DeepSeek instruction")
    parser.add_argument("--deepseek-agent", action="store_true",
                        help="Let DeepSeek recover from failed wrist views and verify the harvest")
    parser.add_argument("--deepseek-mission", action="store_true",
                        help="Let DeepSeek make checked route, arm branch, delivery and departure decisions")
    parser.add_argument("--mission-rule-baseline", action="store_true",
                        help="Use local ranking with the same whole-mission tools for comparison")
    parser.add_argument("--mission-route-evidence", action="append", type=Path, default=[],
                        help="Use recorded Gazebo departure refusals when evaluating the same station")
    parser.add_argument("--simulate-first-wrist-depth-dropout", action="store_true",
                        help="In agent simulation, drop only the first wrist depth frame for a recovery test")
    parser.add_argument("--mobile-map", type=lambda value: Path(value).resolve())
    parser.add_argument("--mobile-park-rank", type=int, default=0,
                        help="Select a nearby parking pose from the checked mobile routes")
    args = parser.parse_args()
    if (args.mission_rule_baseline or args.mission_route_evidence) and not args.deepseek_mission:
        parser.error("Mission comparisons and route evidence require --deepseek-mission")
    args.deepseek_agent = args.deepseek_agent or args.deepseek_mission
    args.wide_wrist_scout = args.wide_wrist_scout or args.deepseek_mission
    args.slim_jaws = args.slim_jaws or args.jaw_extension_mm is not None
    if not math.isfinite(args.right_yaw) or abs(args.right_yaw) > math.pi:
        parser.error("Specify a finite calibration yaw in radians")
    if any(not all(math.isfinite(v) for v in hint) for hint in args.tray_hint):
        parser.error("Tray hints must contain finite positions and rotations")
    if args.carry_speed_m_s is not None and not (.02 <= args.carry_speed_m_s <= .055 and args.jaw_extension_mm):
        parser.error("A loaded speed between .02 and .055 m/s requires tapered jaws")
    if args.finger_damping is not None and not (0. < args.finger_damping <= 24. and args.jaw_extension_mm):
        parser.error("Specify extra grip damping within 24 N s/m for tapered jaws")
    if args.approach_hint is not None and not all(math.isfinite(v) and abs(v) <= math.pi for v in args.approach_hint):
        parser.error("Specify two finite approach angles in radians")
    if args.approach_joints is not None and (args.approach_hint is None
            or not all(math.isfinite(v) for v in args.approach_joints)):
        parser.error("A joint seed requires the corresponding witnessed approach angles")
    if not 0. <= args.stem_drop_m <= .018:
        parser.error("Specify a finite stem drop between 0 and 0.018 m")
    waits = (args.gui_preview_sec, args.gui_hold_sec)
    if not all(math.isfinite(v) and v >= 0. for v in waits) or (any(waits) and not args.gui):
        parser.error("Preview and hold durations require --gui and nonnegative finite seconds")
    if args.park_rank < 0 or (args.park_rank and args.layout is None):
        parser.error("Parking ranks are nonnegative and require a layout")
    if args.soft_contact and (args.slim_jaws or args.rank_angles):
        parser.error("Slender gripper and ranked angle trials require strict collision checks")
    if args.mobile_park_rank < 0 or ((args.mobile_park_rank or args.mobile_map) and not args.mobile):
        parser.error("A nonnegative mobile parking rank and a mobile map require --mobile")
    if args.mobile and not args.pick:
        parser.error("Mobile harvest requires --pick")
    if args.mobile_exit_distance is not None and (not args.mobile or not 1. <= args.mobile_exit_distance <= 2.):
        parser.error("The mobile exit distance is within 1 to 2 m of the checked approach lane")
    if args.panorama and not args.mobile:
        parser.error("Panorama requires the mobile wrist RGB-D harvest")
    if args.deepseek_agent and (not args.deepseek_task or args.rank_angles or args.soft_contact):
        parser.error("Agent recovery requires --deepseek-task and the standard strictly checked wrist views")
    if args.simulate_first_wrist_depth_dropout and not args.deepseek_agent:
        parser.error("The first-frame fault injection requires --deepseek-agent")
    if args.deepseek_task:
        from panorama_selector import require_config

        if not args.panorama or not args.deepseek_task.strip():
            parser.error("A DeepSeek task requires --panorama and a nonempty instruction")
        if not args.mission_rule_baseline:
            try:
                require_config()
            except ValueError as error:
                parser.error(str(error))
    if args.record_episode and (not args.pick or args.mobile or args.soft_contact):
        parser.error("Recording uses parked, collision-checked full harvest")
    if args.policy_fit and (not args.pick or args.jaw_extension_mm != 5 or args.mobile
                            or args.record_episode != args.recover_from_policy):
        parser.error("Policy evaluation requires a parked 5 mm tapered-jaw pick")
    if args.recover_from_policy and (not args.policy_fit or not args.record_episode):
        parser.error("Recovery requires --record-episode and --policy-fit")
    if args.recover_if_policy_stops and (not args.policy_fit or args.recover_from_policy):
        parser.error("Visual takeover requires a policy evaluation outside data collection")
    if not 1 <= args.policy_chunks <= 300:
        parser.error("--policy-chunks must be between 1 and 300")
    args.record_video = False
    args.observe_only = not args.pick
    mobile = None
    capture = None
    policy = None
    prelude = None
    panorama = None
    agent = None
    if args.record_episode:
        from episode_capture import record_episode

        args.adaptive_carry = args.oblique_carry = True
        capture = partial(record_episode, overview=args.record_overview)
    if args.policy_fit:
        from visual_vla_rollout import MotionFeedback, recovery_start, rollout

        args.policy_feedback = MotionFeedback
        if args.recover_from_policy:
            prelude = partial(recovery_start, fit=args.policy_fit, chunks=args.policy_chunks)
        elif args.recover_if_policy_stops:
            args.adaptive_carry = args.oblique_carry = True
            prelude = partial(recovery_start, fit=args.policy_fit, chunks=args.policy_chunks, record=False)
        else:
            policy = partial(rollout, fit=args.policy_fit, chunks=args.policy_chunks)
    if args.mobile:
        from mobile_trial import MobileStation

        report = Path(robot.__file__).resolve().parents[2]
        navigation_map = args.mobile_map or report / "ros2_ws/src/agribot_autonomy/maps/orchard_v2_map6.yaml"
        mobile = MobileStation(navigation_map, args.mobile_park_rank,
                               reverse_speed_m_s=.035 if args.panorama else .045,
                               exit_distance=args.mobile_exit_distance)
    if args.panorama:
        from panorama_harvest import Panorama

        panorama = Panorama(args.deepseek_task)
    if args.deepseek_agent:
        from harvest_agent import HarvestAgent

        agent = HarvestAgent(args.deepseek_task, args.output, approach_seed=args.approach_joints,
                             mission=args.deepseek_mission, stem_drop=args.stem_drop_m,
                             rule_baseline=args.mission_rule_baseline)
        if args.mission_route_evidence:
            from mission_planning import failed_exit_lanes

            agent.route_failures = failed_exit_lanes(args.mission_route_evidence)
    with trial_profile(args):
        robot.run(args, mobile=mobile, capture=capture, policy=policy, prelude=prelude, panorama=panorama,
                  agent=agent)


def bounded_scouts(choose, limit):
    """Spend the single execution only after a scout yields a screened frame."""
    scouts = 0
    committed = False

    def frames(arm, fruit, up):
        nonlocal scouts, committed
        if committed or scouts >= limit:
            return
        scouts += 1
        for frame in choose(arm, fruit, up, scouts):
            committed = True
            yield frame
            return

    return frames


@contextmanager
def trial_profile(args, *, single_ranked_attempt=False, max_scouts=1, max_scout_views=1):
    if any(not isinstance(n, int) or n < 1 for n in (max_scouts, max_scout_views)):
        raise ValueError("Expected positive scout and viewpoint limits")
    original = robot.arm_class
    original_apples = robot.apples
    original_stem = robot.stem
    original_track = robot.track_stem
    original_carry = robot.carry_visual
    original_optics = robot.configure_optics
    frame_generator = robot.grasp_frames

    def original_frames(arm, fruit, up):
        hint = getattr(args, "approach_hint", None)
        return frame_generator(arm, fruit, up, wide=getattr(args, "wide_wrist_scout", False),
                               prior=tuple(hint) if hint is not None else getattr(args, "reference_angles", None))
    last_stem = None
    scout_id = 0

    def append_evidence(name, data):
        with (args.output / name).open("a") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")

    def arm_class(engine, model):
        arm = original(engine, model)
        feedback = getattr(args, "policy_feedback", None)
        if feedback is not None:
            arm = feedback(arm)

        class MeasuredBase(arm):
            def fresh_wrist(self, *values, **kwargs):
                rgb, depth, stamp = super().fresh_wrist(*values, **kwargs)
                if getattr(args, "simulate_first_wrist_depth_dropout", False) and not getattr(
                        self, "first_depth_dropout_injected", False):
                    import numpy as np

                    self.first_depth_dropout_injected = True
                    self.event("simulated_first_wrist_depth_dropout", stamp_ns=stamp)
                    depth = np.full_like(depth, np.nan)
                return rgb, depth, stamp

            def forecast_transfer(self, joints, body, point, axis, approach):
                check = partial(certify_forecast, self) if getattr(args, "panorama", False) else None
                return forecast_transfer(self.plant, joints, body, point, axis, approach, certify=check)

            def forecast_mission_delivery(self, joints, body, point, axis, approach):
                return forecast_options(self.plant, joints, body, point, axis, approach,
                                        certify=partial(certify_forecast, self), limit=2)

            def check_grasp_state(self, joints, fingers):
                from moveit_msgs.srv import GetStateValidity

                state = self.state([*joints, *fingers])
                check = self.call("/check_state_validity", GetStateValidity,
                                  GetStateValidity.Request(robot_state=state, group_name="arm"))
                if not check.valid:
                    contacts = [(item.contact_body_1, item.contact_body_2) for item in check.contacts]
                    raise RuntimeError(f"Predicted clamp configuration intersects the scene: {contacts}")

            def environment(self, observation):
                (args.output / "measured_base.json").write_text(json.dumps({
                    "base_in_world": observation["base_in_world"], "right_yaw_rad": args.right_yaw,
                    "shadow_fallback": args.shadow_fallback, "observe_only": args.observe_only,
                    "stem_drop_m": args.stem_drop_m}) + "\n")
                return super().environment(observation)

            def strict_cartesian(self, start, target):
                return super().cartesian(start, target)

            def cartesian(self, start, target):
                nonlocal last_stem
                p, q = target.position, target.orientation
                p, q = [p.x, p.y, p.z], [q.x, q.y, q.z, q.w]
                terminal = (args.soft_contact and last_stem is not None and
                            time.monotonic() - last_stem[1] < 1. and all(abs(a - b) < 1.e-6
                                                                       for a, b in zip(p, last_stem[0])))
                if terminal:
                    last_stem = None
                try:
                    return super().cartesian(start, target)
                except RuntimeError as error:
                    if terminal and str(error).startswith("Incomplete collision-checked approach"):
                        try:
                            motion, witness = soft_contact.plan(self, start, target)
                        except (RuntimeError, TimeoutError, ValueError) as refusal:
                            append_evidence("soft_contact.jsonl", {"accepted": False, "strict": str(error),
                                                                  "reason": str(refusal)})
                        else:
                            append_evidence("soft_contact.jsonl", {"accepted": True, "strict": str(error), **witness})
                            return motion
                    if args.diagnose_ik:
                        try:
                            self.ik(p, q, start)
                            endpoint = "A collision-free endpoint IK exists, but the path was rejected"
                        except (RuntimeError, TimeoutError) as diagnostic:
                            endpoint = str(diagnostic)
                        append_evidence("cartesian_refusals.jsonl", {"point": p, "quaternion": q,
                                        "path": str(error), "endpoint": endpoint})
                    raise

        return MeasuredBase

    def candidates(rgb, depth, camera, **ranges):
        normal = list(original_apples(rgb, depth, camera, **ranges))
        yield from normal
        if args.fruit_fill:
            for fruit in original_apples(saturated_red(rgb), depth, camera, **ranges):
                if all(float(((fruit.center - other.center) ** 2).sum()) >= .027 ** 2 for other in normal):
                    normal.append(fruit)
                    yield fruit
        if not args.shadow_fallback or not math.isclose(camera.hfov, robot.OVERVIEW_FOV):
            return
        for fruit in find_shadow_fruit(rgb, depth, camera.origin, camera.rotation, camera.hfov):
            if all(float(((fruit.center - other.center) ** 2).sum()) >= .027 ** 2 for other in normal):
                yield fruit

    def select_stem(depth, camera, fruit, up):
        estimate = original_stem(depth, camera, fruit, up)
        if args.stem_drop_m == 0. or estimate is None:
            return estimate
        point, axis, support = estimate
        # Stay on the observed stalk and require fresh depth at the new height.
        lower = original_track(depth, camera, point - args.stem_drop_m * axis, axis)
        selected = estimate if lower is None else lower
        append_evidence("stem_candidates.jsonl", {"nominal": point.tolist(), "nominal_support": support,
                        "point": selected[0].tolist(), "support": selected[2], "lower": lower is not None})
        return selected

    def track(depth, camera, point, axis):
        nonlocal last_stem
        tracked = original_track(depth, camera, point, axis)
        last_stem = None if tracked is None else (tracked[0], time.monotonic())
        return tracked

    def carry(arm, model, trace, offset, metrics):
        if metrics.get("gripper", {}).get("custody_model") == "measured_stem_contact":
            return carry_without_replanning(arm, model, trace, offset, metrics, getattr(args, "tray_hint", ()),
                                            speed=getattr(args, "carry_speed_m_s", None),
                                            prefer_forecast=getattr(args, "panorama", False))
        try:
            original_carry(arm, model, trace, offset, metrics)
        except RuntimeError as error:
            if not args.adaptive_carry or str(error) != "No low-rotation, collision-checked visual carry path to tray":
                raise
            pitched_tray(arm, model, trace, offset, metrics, oblique=getattr(args, "oblique_carry", False))

    def optics(engine, scene):
        original_optics(engine, scene)
        if getattr(args, "panorama", False):
            from panorama_harvest import mount

            mount(engine, scene / "world.sdf")
        if args.slim_jaws:
            tool = stage_slim_jaws(scene, extension_mm=getattr(args, "jaw_extension_mm", None) or 0)
            (args.output / "gripper.json").write_text(json.dumps(tool) + "\n")
        if args.fruit_fill:
            count = fruit_fill(scene / "world.sdf")
            (args.output / "fruit_fill.json").write_text(json.dumps({"textured_apple_visuals": count}) + "\n")

    def screen(arm, fruit, up, attempt):
        return grasp_ranking.choose(arm, fruit, up, original_frames, args.output,
                                    lambda row: append_evidence("angle_ranking.jsonl", row), attempt,
                                    screened_only=single_ranked_attempt, max_scout_views=max_scout_views)

    def unbounded_frames(arm, fruit, up):
        nonlocal scout_id
        if not args.rank_angles:
            return original_frames(arm, fruit, up)
        scout_id += 1
        return screen(arm, fruit, up, scout_id)

    frames = bounded_scouts(screen, max_scouts) if args.rank_angles and single_ranked_attempt else unbounded_frames
    left, right = robot.OVERVIEW
    cameras = (left, (*right[:-1], args.right_yaw))
    with (patch.object(robot, "OVERVIEW", cameras), patch.object(robot, "arm_class", arm_class),
          patch.object(robot, "apples", candidates), patch.object(robot, "stem", select_stem),
          patch.object(robot, "carry_visual", carry), patch.object(robot, "configure_optics", optics),
          patch.object(robot, "track_stem", track), patch.object(robot, "grasp_frames", frames)):
        yield


if __name__ == "__main__":
    main()
