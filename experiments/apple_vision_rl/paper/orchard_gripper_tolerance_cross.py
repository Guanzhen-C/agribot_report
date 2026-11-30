"""Cross checked terminal trim actions with a physical private pad-center tolerance."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import orchard_anchor_measured_handoff as measured
from . import orchard_anchor_temporal_handoff as temporal
from . import orchard_contact_truth as truth
from . import orchard_four_wheel_brake as brakes
from . import orchard_matched_fixture_capture as capture
from . import orchard_mobile_reserved_parking as parking
from . import orchard_mobile_scout as mobile
from . import orchard_native_scout_choice as native
from . import orchard_physical_outcome_cross as cross
from . import orchard_routed_mobile_transfer as edge
from . import stem_transport_centered as centered
from .anchored_reach import transport_angle
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_anchor_route_bank import STAGE_M
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


SCHEMA = "physical-jaw-midline-checked-terminal-trims-v90"
BIAS_M, TRIM_M = .00053, .00018
TREES = (329, 137)
SIDES = {329: "aimed_plus", 137: "aimed_minus"}
FINGERS = ("manipulator_finger1", "manipulator_finger2")
FLAGS = ("can_required_for_motion", "hpm6750_enabled")


def schedule():
    for i, tree in enumerate(TREES):
        yield tree, 0, 0
        for j, bias in enumerate((1, -1)[::(-1 if i else 1)]):
            for trim in (-1, 1)[::(-1 if (i + j) % 2 else 1)]:
                yield tree, bias, trim


def safety(scene):
    private = scene / "rdk/mission.json"
    if private.is_symlink() or any(read(private)[k] is not False for k in FLAGS):
        raise RuntimeError("This calibration intervention is permitted only in a private software simulator")


def pose_string(v):
    return " ".join(format(float(w), ".15g") for w in v)


def pads(world, robot, bias):
    if abs(bias) > BIAS_M or world is None:
        raise ValueError("Unexpected scene or declared gripper tolerance")
    result = {}
    for name in FINGERS:
        sdf, urdf = world.find(f"link[@name='{name}']"), robot.find(f"link[@name='{name}']")
        visible = sdf.find("visual[@name='stem_soft_pad_visual']")
        collision = sdf.find("collision[@name='stem_soft_pad_collision']")
        if urdf is None or visible is None or collision is None:
            raise ValueError("Mandatory physical and visible pad geometry was not found")
        xyzrpy = list(map(float, collision.findtext("pose").split()))
        box = list(map(float, collision.findtext("geometry/box/size").split()))
        if (list(map(float, visible.findtext("pose").split())) != xyzrpy or
                list(map(float, visible.findtext("geometry/box/size").split())) != box or len(xyzrpy) != 6 or
                len(box) != 3 or not np.isfinite([*xyzrpy, *box]).all()):
            raise ValueError("Rendered pad and physical contact box must agree from the start")
        moved = xyzrpy.copy()
        moved[1] += bias
        for render in (visible, collision):
            render.find("pose").text = pose_string(moved)
        contact = urdf.find("collision[@name='stem_soft_pad_collision']")
        if contact is not None:
            urdf.remove(contact)
        contact = ET.SubElement(urdf, "collision", name="stem_soft_pad_collision")
        ET.SubElement(contact, "origin", xyz=pose_string(moved[:3]), rpy=pose_string(moved[3:]))
        ET.SubElement(ET.SubElement(contact, "geometry"), "box", size=pose_string(box))
        result[name] = dict(original_pose=xyzrpy, pose=moved, size=box)
    return result


def calibrate(scene, p):
    safety(scene)
    path, moveit = scene / "world.sdf", scene / "rdk/arm_moveit.yaml"
    tree = ET.parse(path)
    if path.is_symlink() or tree.find(f"world/model[@name='{capture.FIXTURE_ID}']") is not None:
        raise RuntimeError("Do not edit the original canopy or use an artificially obstructed setup")
    data = yaml.safe_load(moveit.read_text())
    params = data["/**"]["ros__parameters"]
    robot = ET.fromstring(params["robot_description"])
    changed = pads(tree.find("world/model[@name='hil_ackermann']"), robot, p["bias_m"])
    params["robot_description"] = ET.tostring(robot, encoding="unicode")
    target = moveit.with_suffix(".v90.yaml")
    with target.open("x") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    target.replace(moveit)
    tree.write(path, encoding="utf-8")
    save(scene / "pad_geometry.json", dict(schema=SCHEMA, bias_m=p["bias_m"], trim_m=p["trim_m"], pads=changed,
         inputs=fingerprints([moveit]), holdout=False,
         scope="Known simulated pad midpoint tolerance. SDF visual, collision and MoveIt model agree. "
               "No injected ground-truth parameter enters the VLA inputs."))


def freeze(previous, scout, reserved, root):
    a, b, c = previous / "verified_outcomes.json", previous / "independent_side_anchors/verified_side_anchors.json", scout / "verified.json"
    parent, side, measured_scout = map(read, (a, b, c))
    if (set(TREES) & {r["tree"] for r in read(reserved)["rows"]} or
            len([r for r in parent["rows"] if r["tree"] == 329 and r["full"]]) != 2 or
            not any(r["tree"] == 137 and r["tray"] and r["optical"] for r in side["rows"])):
        raise ValueError("The two development targets require proven private natural endpoints and no confirmation use")
    existing, = [p["conditions"]["natural"] for p in measured_scout["cases"] if p["tree"] == 329]
    if not all(q["useful"] for q in existing["options"].values()):
        raise ValueError("Do not choose a natural branch that lacks both prior physical view options")
    previous_p = {329: previous / "manifest_reissue/t329_minus_plus/protocol.json",
                  137: previous / "t137_plus_minus/protocol.json"}
    shared = parent["inputs"] | side["inputs"] | measured_scout["inputs"] | fingerprints([
        Path(__file__), Path(truth.__file__), Path(measured.__file__), a, b, c, reserved, *previous_p.values(),
    ])
    locks = {}
    for tree, p in previous_p.items():
        old = read(p)
        if tree == 329:
            source = Path(old["stationary"])
            n = read(source)
            shared |= old["inputs"] | n["inputs"] | fingerprints([source])
        else:
            n = old
            shared |= old["inputs"]
        locks[tree] = (old, n)
    require_hashes(shared)
    root.mkdir(parents=True, exist_ok=False)
    protocols, records = [], []
    tokens = {-1: "minus", 0: "nominal", 1: "plus"}
    for tree, bias, trim in schedule():
        ident = f"t{tree:03d}_{tokens[bias]}_{tokens[trim]}"
        case = root / ident
        case.mkdir()
        old, source = locks[tree]
        known = source | dict(inputs=shared, roles=["natural"], physical_profiles={"natural": {"twig": False}},
                              policy_arm="edge_learned")
        record = dict(id=ident, tree=tree, site=source["job"]["site"], fixture="natural", side=SIDES[tree],
                      mode=old["study_mode"], bias_m=BIAS_M * bias, trim_m=TRIM_M * trim)
        cfg = {k: v for k, v in (old if tree == 329 else known).items() if k not in ("reissue", "original")}
        if tree == 329:
            node = case / "native.json"
            save(node, known)
            cfg |= dict(stationary=str(node), profiles=["natural"], inputs=shared | fingerprints([node]))
        cfg |= dict(tolerance_schema=SCHEMA, fixture="natural", bias_m=record["bias_m"], trim_m=record["trim_m"],
                    side=record["side"], case=record)
        path = case / "protocol.json"
        save(path, cfg)
        protocols.append(path)
        records.append(record)
    save(root / "roster.json", dict(schema=SCHEMA, cases=records, inputs=shared | fingerprints(protocols),
          scope="Mismatched-pad diagnostic on original canopy. Original 8s native optics and closure guards. "
                "t329 loaded, t137 stationary only. No held-out policy execution."))
    print(json.dumps(records), flush=True)


def shifted_terminal(terminal, trim):
    orient = Rotation.from_quat(terminal[3:])
    v = orient.apply([0., trim, 0.])
    return [*(np.asarray(terminal[:3]) + v).tolist(), *terminal[3:]]


def factory(original, cfg, out, optical, p):
    from task_vla_wire import Action
    from .chain_oracle import frame_at_grasp
    from .chain_sweep import PREGRASP_DISTANCE

    parent = temporal.guard_actor(original, cfg, p["side"], out, optical)

    class PhysicalTrim(parent):
        def execute(self, action):
            if action == Action.PREGRASP:
                arm, chain = self.arm, self.paper_chain
                obs = arm.wait_observation()
                arm.environment(obs)
                check = chain.checks
                check.inspect_start(arm.state())
                check.target, check.grasp, check.stem, _ = chain.read_target(self.model)
                base = obs["base_in_world"]
                angles = transport_angle(p["world_approach"], base, check.grasp, check.shoulder, check.stem)
                direction, quat = frame_at_grasp(check.grasp, check.shoulder, check.stem, *angles)
                origin = [*(check.grasp - (PREGRASP_DISTANCE - STAGE_M) * direction).tolist(), *quat]
                terminal = [*check.grasp.tolist(), *quat]
                delta, angle = pose_gap(compose(base, origin), cfg["reference_world_origin"])
                if delta > .006 or angle > .03:
                    raise RuntimeError("Measured natural target left the original approach envelope")
                cfg["approach_angle"] = angles
                cfg["expected"].update(base=base, origin=origin, terminal=terminal)
                arm.event("tolerance_natural_approach", model=self.model, base=base, origin=origin, nominal=terminal,
                          physical_stage_change_m=delta, physical_stage_change_rad=angle)
            if action == Action.CLOSE:
                # The existing raw link recorder is isolated from motion and cameras.
                class Witness:
                    execute = staticmethod(lambda owner, command: super(PhysicalTrim, owner).execute(command))

                with patch.object(centered, "CenteredRollout", Witness), truth.install():
                    return Witness.execute(self, action)
            return super().execute(action)

        def advance(self):
            native_routes = measured.routes
            requested = []

            def with_trim(origin, terminal):
                raw = native_routes(origin, terminal)
                aimed = shifted_terminal(terminal, p["trim_m"])
                a, b, _, back = raw[p["side"]]
                self.arm.event("tolerance_terminal_goal", side=p["side"], trim_m=p["trim_m"],
                               nominal=terminal, planned=aimed, horizon_ns=cross.T_SIM_NS,
                               prior_camera_positions=[a, b])
                requested.append(aimed)
                return raw | {p["side"]: [a, b, aimed, back]}

            with patch.object(measured, "routes", with_trim):
                outcome = super().advance()
            if len(requested) != 1:
                raise RuntimeError("The terminal trim must be part of one checked measured route")
            final = self.verified_frame
            d, r = pose_gap(final["tcp"], requested[0])
            if d > .0015 or r > .012:
                raise RuntimeError("Physical terminal tool did not agree with its registered trim")
            self.arm.event("tolerance_terminal_measured", frame=final["path"], actual=final["tcp"],
                           error_m=d, error_rad=r)
            return outcome

    return PhysicalTrim


def worker(case):
    import full_local
    from . import orchard_fixed_world_mobile as fixed

    measured.isolated()
    p = read(case / "protocol.json")
    require_hashes(p["inputs"])
    out = case / "trial"
    if p["tolerance_schema"] != SCHEMA or p["fixture"] != "natural" or p["case"]["side"] != p["side"]:
        raise ValueError("Run only the frozen jaw tolerance study")
    if p["study_mode"] == "mobile":
        from agribot_hil_apple.harvest import Harvester
        from . import mobile_trial

        q = read(Path(p["stationary"]))
        original, run = mobile_trial.prepare_mobile, mobile_trial.MobilePick.run_mobile

        def prepare(asset, args, scene):
            info = original(asset, args, scene)
            calibrate(scene, p)
            brakes.mount(scene, p["wheel_plugin"], 40., True)
            world = scene / "world.sdf"
            doc = ET.parse(world)
            ET.SubElement(doc.find("world"), "plugin", name="mobile_research_fixed_parking", filename=p["fixed_plugin"])
            doc.write(world, encoding="utf-8")
            return info

        def execute(self):
            brakes.witness_ready(self, True)
            return run(self)

        def no_added_twig(world, spec):
            if spec != {"twig": False} or ET.parse(world).find(f"world/model[@name='{capture.FIXTURE_ID}']") is not None:
                raise RuntimeError("Use the natural scene only")

        with ExitStack() as stack:
            stack.enter_context(edge.install(q))
            for obj, attr, value in (
                (native, "actor", lambda original, cfg, profile, out, optics: factory(original, cfg, out, optics, p)),
                (capture, "twig_world", no_added_twig), (mobile_trial, "prepare_mobile", prepare),
                (Harvester, "parking_fixture", parking.fixed), (mobile_trial.MobilePick, "run_mobile", execute),
                (mobile_trial.MobilePick, "arrived", fixed.arrival(mobile_trial.MobilePick.arrived)),
            ):
                stack.enter_context(patch.object(obj, attr, value))
            mobile.worker(case, "natural", out)
    elif p["study_mode"] == "stationary":
        start, original = full_local.prepare, measured.actor_class

        def prepare(*a, **k):
            env = start(*a, **k)
            calibrate(a[1], p)
            return env

        with (simulation_slot(), edge.install(p), patch.object(full_local, "prepare", prepare),
              patch.object(measured, "actor_class", lambda cfg, role, out, optics: factory(original, cfg, out, optics, p))):
            measured.worker(case, "natural", out)
    else:
        raise ValueError("Unsupported simulation assignment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "record", "worker"))
    for name in ("root", "prior", "scout", "reserved"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=name == "root")
    parser.add_argument("--limit", type=int, default=100)
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.prior, a.scout, a.reserved, a.root)
    elif a.command == "record":
        with patch.object(cross, "__spec__", __spec__):
            cross.record(a.root, a.limit)
    else:
        worker(a.root)
