"""Collect causal three-view stem evidence and physical near-boundary contact labels."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .collect import EXPERIMENT, simulation_slot
from .contact_protocol import CLOSE_M, OPEN_M
from .joint_stations import read, save
from .orchard_confirmation_cohort import SCHEMA as RESERVED_SCHEMA
from .stem_transport_capture import MID_M, PHASES, SCHEMA as SOURCE_SCHEMA


SCHEMA = "near-capture-boundary-contact-bank-v66"
OFFSETS_MM = (-1.0, -.68, -.36, 0., .36, .68, 1.0)
MAX_SHIFT_M = .009
HERE = Path(__file__).resolve().parent


def schedule(tree):
    offsets = list(OFFSETS_MM)
    random.Random(f"418933:{tree}").shuffle(offsets)
    return [dict(index=i, lateral_mm=v) for i, v in enumerate(offsets)]


def freeze(source, reserved, root):
    original, independent = read(source), read(reserved)
    if original["schema"] != SOURCE_SCHEMA or independent["schema"] != RESERVED_SCHEMA:
        raise ValueError("Use the original development cohort and separate confirmation roster")
    require_hashes(original["inputs"])
    require_hashes(independent["inputs"])
    forbidden = {r["tree"] for r in independent["rows"]}
    jobs = [r | dict(probes=schedule(r["tree"])) for r in original["jobs"]]
    ids = [j["tree"] for j in jobs]
    if len(ids) != len(set(ids)) or forbidden.intersection(ids):
        raise ValueError("No development capture may contain a reserved confirmation target")
    code = [Path(__file__), EXPERIMENT/"full_local.py", EXPERIMENT/"task_vla_rollout.py",
            *[HERE/p for p in ("contact_protocol.py", "contact_trial.py", "orchard_contact_truth.py",
                                "approach_trial.py", "stem_match_trial.py", "stem_transport_trial.py")]]
    inputs = original["inputs"] | fingerprints([source, reserved, *code])
    root.mkdir(parents=True, exist_ok=False)
    save(root/"protocol.json", dict(schema=SCHEMA, inputs=inputs, catalogue=original["catalogue"],
         chain=original["chain"], jobs=jobs, groups=original["groups"], excluded=sorted(forbidden),
         scope="Only isolated parked Gazebo development trials, not policy evaluation. Simulator geometry "
               "nominates acquisition poses and supervision only. No driving or detachment for harvest."))
    print(json.dumps(dict(trees=len(jobs), scheduled=sum(len(j["probes"]) for j in jobs),
                          groups=original["groups"])), flush=True)


def isolated():
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("96", "1"):
        raise RuntimeError("This worker only accepts the private Gazebo domain")


@contextmanager
def link_witness(arm, model):
    from gazebo_msgs.msg import LinkStates
    from rclpy.qos import qos_profile_sensor_data
    from task_vla_rollout import quaternion, xyz
    from .orchard_contact_truth import PARTS

    packets, ramps = deque(maxlen=2048), []
    wanted = {f"hil_ackermann::{part}": part for part in PARTS} | {model+"::fruit": "fruit"}
    send = arm.send_samples

    def observe(message):
        links = {wanted[n]: [*xyz(p.position), *quaternion(p.orientation)]
                 for n, p in zip(message.name, message.pose, strict=True) if n in wanted}
        if len(links) == len(wanted):
            packets.append(dict(wall_ns=time.monotonic_ns(), receipt_clock_ns=arm.get_clock().now().nanoseconds,
                                links=links))

    def mark(names, samples, delays):
        if len(names) == 8 and len(samples) == 41 and np.allclose(samples[-1][-2:], CLOSE_M, atol=1e-9, rtol=0):
            ramps.append(dict(wall_ns=time.monotonic_ns(), issued_clock_ns=arm.get_clock().now().nanoseconds,
                              joint_names=list(names), to_jaws_m=np.asarray(samples[-1])[-2:].tolist()))
        return send(names, samples, delays)

    sub = arm.create_subscription(LinkStates, "/gazebo/link_states", observe, qos_profile_sensor_data)
    arm.send_samples = mark
    try:
        yield packets, ramps
    finally:
        arm.send_samples = send
        arm.destroy_subscription(sub)


def collect(arm, manifest, job, root):
    from agribot_hil_apple.harvest import Harvester
    from task_vla_rollout import WholePick
    from task_vla_wire import Action
    from .chain_sweep import PREGRASP_DISTANCE
    from .contact_trial import move
    from .orchard_contact_truth import geometry
    from .stem_axis import jaw_intercept, stem_in_shell
    from .stem_match_plan import RESET_HEIGHT_M, pose_gap
    from .stem_match_trial import TreeFixture, refreshed_scene
    from .stem_transport_trial import capture

    arrived = arm.wait_observation()["base_in_world"]
    yaw = Rotation.from_quat(arrived[3:]).as_euler("xyz")[2]
    if (not np.isfinite(arrived).all() or math.dist(arrived[:2], job["park"][:2]) > .06 or
            abs(math.remainder(yaw-job["park"][2], math.tau)) > .10):
        raise RuntimeError("The research base did not settle at its registered park")
    candidates = arm.candidates()
    if len(candidates) != 1 or len(candidates[0]) != 1:
        raise RuntimeError("Use one frozen annotated target for the contact data")
    pick = WholePick(arm, candidates[0], "left", root/"unused_task")
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        fixture = TreeFixture(arm, pick.model)
        stem = manifest["fruit_socket_to_branch_m"][pick.model]
        shape = geometry(root/"scene/world.sdf", pick.model)
        jaw = Rotation.from_quat(pick.q).apply([0.,1.,0.])
        middle = pick.target + MID_M*pick.direction
        nominal = pick.target + PREGRASP_DISTANCE*pick.direction
        base = arm.wait_observation()["base_in_world"]
        center = jaw_intercept(stem_in_shell(fixture.nominal, stem, [*nominal, *pick.q], base))
        if not math.isfinite(center) or any(abs(center+q*.001) > MAX_SHIFT_M for q in OFFSETS_MM):
            raise ValueError("The whole sample menu must fit the bounded lateral perturbation")
        setup = dict(job=job, model=pick.model, stem_m=stem, nominal_fruit=fixture.nominal, base=base,
                     pad_geometry=shape, acquisition_center_m=center, physical_can=False)
        save(root/"setup.json", setup)
        reset = [fixture.nominal[0], fixture.nominal[1], fixture.nominal[2]+RESET_HEIGHT_M, *fixture.nominal[3:]]
        stamps = (-1, -1)
        for req in job["probes"]:
            out = root/f"probe_{req['index']:02d}"
            out.mkdir()
            live = fixture.measure()
            target = nominal+(center + req["lateral_mm"]*.001)*jaw
            row = dict(req, frames={}, model=pick.model, site=job["site"], label="not_closed")
            with link_witness(arm, pick.model) as (packets, ramps):
                try:
                    if pose_gap(live, fixture.nominal)[0] > .0007:
                        raise ValueError("The fruit did not return to the original branch pose")
                    refreshed_scene(arm, pick)
                    for phase, dest in zip(PHASES, (pick.target, middle, target), strict=True):
                        move(arm, dest, pick.q)
                        sample = capture(pick, fixture, out, phase, dest, live, stamps)
                        stamps = sample["observation"]["matched_ns"]
                        row["frames"][phase] = sample
                    row.update(arm.measure_closure(pick.model, out))
                except (RuntimeError, TimeoutError, ValueError) as error:
                    row["error"] = str(error)
                receipt = out/"link_states.json"
                save(receipt, dict(model=pick.model, packets=list(packets), ramps=ramps,
                                   clock="headerless LinkStates, monotonic and sim receipt clocks"))
                row["links"] = str(receipt)
                row["links_sha256"] = fingerprints([receipt])[str(receipt)]
            save(out/"probe.json", row)
            print(json.dumps(dict(job=job["id"], index=req["index"], label=row["label"],
                                  frames=list(row["frames"]), error=row.get("error"))), flush=True)
            if row["label"] == "other_contact":
                raise RuntimeError("The probe contacted a part other than the target stem")
            if ramps:
                # Reset after recording so the next case starts with unloaded, open pads.
                fixture.reseat(reset, reset=True)
                refreshed_scene(arm, pick)
                arm.fingers(OPEN_M)
                move(arm, middle, pick.q)
                move(arm, pick.target, pick.q)
                fixture.reseat(fixture.nominal)
            else:
                move(arm, middle, pick.q)
                move(arm, pick.target, pick.q)
        refreshed_scene(arm, pick)
        Harvester.stow(arm)
        arm.transit_hold(True)
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def worker(plan, job_id, out):
    from full_local import prepare, start_stack
    import rclpy
    from .contact_trial import ContactHarvester, add_validation_group
    from .stem_view_trial import light_private_world

    cat = read(Path(plan["catalogue"]))
    require_hashes(cat["fingerprints"])
    job, = (j for j in plan["jobs"] if j["id"] == job_id)
    out.mkdir(parents=True, exist_ok=False)
    scene = out/"scene"
    chain = dict(weights=plan["chain"], order="learned", budget=14, ik_sec=.32, plan_sec=.75,
                 overview_first=True, ik_priority=True)
    manifest = prepare(Path(cat["source"]), scene, True, job["park"], True,
                       wood_cache=Path(cat["wood_cache"]), paper_sites=[job["site"]], paper_chain=chain)
    model, = manifest["pickup_stops"][0]["target_models"]
    light_private_world(scene/"world.sdf", model, job)
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack, scene, out, True)
            arm = ContactHarvester(scene/"rdk", out)
            try:
                collect(arm, manifest, job, out)
                save(out/"completed.json", dict(job=job_id, physical_can=False))
            except Exception as error:
                arm.event("contact_bank_worker_failed", error=str(error))
                raise
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def record(root, plan, limit):
    attempts = root/"attempts"
    attempts.mkdir(exist_ok=True)
    pending = [j for j in plan["jobs"] if not (attempts/(j["id"]+".json")).exists()]
    with simulation_slot():
        for job in pending[:limit]:
            out = root/job["id"]
            args = [sys.executable, "-m", __spec__.name, "worker", "--root", str(root), "--job", job["id"],
                    "--output", str(out)]
            log = out.with_suffix(".log")
            with log.open("x") as stream:
                proc = subprocess.run(args, cwd=EXPERIMENT.parents[1], check=False, stdout=stream, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, ROS_LOG_DIR=str(root/"ros_logs")))
            receipts = sorted(out.glob("probe_*/probe.json"))
            files = [log, out/"scene/world.sdf", out/"setup.json", out/"completed.json", *receipts]
            save(attempts/(job["id"]+".json"), dict(job=job, code=proc.returncode, argv=args,
                 receipts=list(map(str, receipts)), inputs=fingerprints(f for f in files if f.is_file())))
            counts = Counter(read(p)["label"] for p in receipts)
            print(json.dumps(dict(job=job["id"], exit=proc.returncode, counts=counts)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "record", "worker"))
    for key in ("root", "source", "reserved", "output"):
        parser.add_argument("--"+key, type=lambda v: Path(v).resolve(), required=key=="root")
    parser.add_argument("--job")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.source, a.reserved, a.root)
    else:
        isolated()
        p = read(a.root/"protocol.json")
        if p["schema"] != SCHEMA:
            raise ValueError("Only run the registered near-boundary contact bank")
        require_hashes(p["inputs"])
        if a.command == "worker":
            worker(p, a.job, a.output)
        else:
            record(a.root, p, a.limit)
