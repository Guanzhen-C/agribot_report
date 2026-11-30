"""Acquire signed pregrasp RGB-D repeats after a guarded drive, without picking."""

import argparse
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from task_vla_wire import Action
from vla_wire import DEPTH_ROI
from . import orchard_measured_stop_native as native
from .approach_capture import fingerprints, require_hashes
from .contact_protocol import OPEN_M
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_phase_probe import MIN_SPACING_NS
from .orchard_pregrasp_scores import extract
from .orchard_sparse_depth_fit import direction, measured_pair, near
from .stem_match_plan import comparable, pose_gap


SCHEMA = "driven-open-wrist-contour-observations-v100-r4"
STOP = "Registered mobile sparse-depth capture complete; no grasp authorized"
STEP_M = .002
# This window covers data collection only, never an inference or stem-contact deadline.
SIM_NS, WALL_NS = 30_000_000_000, 54_000_000_000


def positions(tree):
    first = STEP_M if tree % 2 == 0 else -STEP_M
    return ((0., 3), (first, 2), (0., 2), (-first, 2), (0., 2))


def freeze(sources, protected, target):
    reserved = {r["tree"] for r in read(protected)["parks"].values()}
    signed = fingerprints([Path(__file__), protected])
    jobs = {}
    for root in sources:
        file = root/"roster.json"
        roster = read(file)
        if roster.get("development") != native.SCHEMA or roster["schema"] != native.reference.SCHEMA:
            raise ValueError("Start only from measured mobile development station locks")
        signed |= roster["inputs"] | fingerprints([file])
        for spec in roster["cases"]:
            if spec["policy"] != "calibrated_cylinder":
                continue
            p = root/spec["id"]/"protocol.json"
            request = read(p)
            original = Path(request["stationary"])
            stationary = read(original)
            if (request["case"] != spec or spec["tree"] in reserved or spec["mode"] != "mobile" or
                    request.get("development_schema") != native.SCHEMA or request["fixture"] != "natural" or
                    stationary["job"]["tree"] != spec["tree"] or stationary["job"]["site"] != spec["site"]):
                raise ValueError("The mobile route, arm or target differed from development admission")
            signed |= request["inputs"] | stationary["inputs"] | fingerprints([p, original])
            key = spec["park_id"]
            if key in jobs and jobs[key][0] != spec:
                raise ValueError("Do not choose among conflicting copies of one physical park")
            jobs.setdefault(key, (spec, request, p))
    require_hashes(signed)
    if not jobs:
        raise ValueError("No private physical stop and camera/arm qualified park")
    target.mkdir(parents=True, exist_ok=False)
    cases, written = [], []
    for tag, (spec, cfg, old) in sorted(jobs.items()):
        row = spec|dict(id=tag+"_open_wrist", source=str(old), script=SCHEMA)
        case = target/row["id"]
        case.mkdir()
        path = case/"protocol.json"
        save(path, cfg|dict(case=row, inputs=signed, observation_capture=SCHEMA,
             capture_positions=[list(q) for q in positions(spec["tree"])],
             limits=dict(sim_ns=SIM_NS, wall_ns=WALL_NS)))
        cases.append(row)
        written.append(path)
    save(target/"roster.json", dict(schema=SCHEMA, inputs=signed|fingerprints(written), cases=cases,
         parks={r["park_id"]: dict(tree=r["tree"],site=r["site"],layout=r["layout"]) for r in cases},
         scope="Capture only. Same original drive/target binding/pregrasp. The original SmolVLA sees live inputs. "
               "Only the research capture can move the open wrist laterally; no ranking, approach to the stem, "
               "closure, detachment or production/hardware control is authorized."))
    print(json.dumps(dict(trees=[r["tree"] for r in cases], candidates=len(cases))), flush=True)


def collect(pick, out, cfg):
    from agribot_hil_apple.harvest import pose

    from .approach_trial import snapshot
    from .contact_trial import socket
    from .orchard_deadline_harvest import matching_state

    arm = pick.arm
    row = cfg["case"]
    stamps = (-1, -1)
    start, wall = arm.get_clock().now().nanoseconds, time.monotonic_ns()
    base = arm.wait_observation()["base_in_world"]
    origin = np.asarray([*pick.target, *pick.q])
    lateral = Rotation.from_quat(origin[3:]).apply([0., 1., 0.])
    ref_socket = socket(arm.wait_observation(), pick.model)
    checks = pick.paper_chain.checks
    if (pick.phase != "pregrasp" or arm.task_sites[pick.model] != row["site"] or pick.offset != 0. or
            cfg["capture_positions"] != [list(q) for q in positions(row["tree"])] or
            cfg["limits"] != dict(sim_ns=SIM_NS, wall_ns=WALL_NS) or
            any(arm.task_manifest[k] is not False for k in native.reference.tolerance.FLAGS)):
        raise RuntimeError("Entry is not the locked simulator's unmodified visible pregrasp")
    journal = dict(groups=[], schema=SCHEMA, origin=origin.tolist(), body=base, site=row["site"],
                   model=pick.model, tree=row["tree"], socket_world=ref_socket, began_ns=start, completed=False)
    store = out/"sparse_capture.json"
    save(out/"sparse_capture_start.json", journal)

    def budget():
        elapsed = arm.get_clock().now().nanoseconds-start
        if not 0 <= elapsed <= SIM_NS or time.monotonic_ns()-wall > WALL_NS:
            raise RuntimeError("Capture-only clock reserve exhausted")
        return start+elapsed

    def verify(goal, offset):
        budget()
        measured = pick.verified_pose(goal, base)
        validity = checks.valid(arm.state())
        actual_offset = float((np.asarray(measured[:3])-origin[:3])@lateral)
        socket_drift = math.dist(socket(arm.wait_observation(), pick.model), ref_socket)
        intended = direction(offset)
        observed = direction(actual_offset)
        error, rotation = pose_gap(measured, goal)
        arm.event("mobile_sparse_pose_check", tcp=list(measured), position_error_m=error, orientation_error_rad=rotation,
                  offset_m=actual_offset, desired_offset_m=offset, action_bin=observed.name, collision_free=validity.valid,
                  socket_drift_m=socket_drift)
        if not validity.valid or socket_drift > .001 or observed != intended:
            raise RuntimeError("The same open fruit or checked camera pose was not retained")
        return measured

    before = verify(origin,0.)
    for i, (offset, count) in enumerate(positions(row["tree"])):
        goal = origin.copy()
        goal[:3] += offset*lateral
        samples = []
        group = dict(index=i, offset_m=offset, commanded=goal.tolist(), frames=samples, before_tcp=list(before),
                     move=None, after_tcp=None)
        journal["groups"].append(group)
        if i:
            joints = arm.state()
            if not checks.valid(joints).valid:
                raise RuntimeError("The freshly measured wrist motion start collided")
            plan = arm.cartesian(joints, pose(goal[:3], goal[3:]))
            if not matching_state(joints, arm.state()):
                raise RuntimeError("The wrist no longer matches the checked trajectory start")
            began = budget()
            arm.execute(plan)
            group["move"] = dict(began_ns=began, ended_ns=budget(), points=len(plan.points))
        before = verify(goal,offset)
        for n in range(count):
            after = tuple(t+MIN_SPACING_NS-1 for t in stamps) if stamps[0] > 0 else stamps
            frame = snapshot(pick, out/f"sparse_g{i:02d}_{n}.npz", goal[:3], after)
            stamps = tuple(frame["matched_ns"])
            samples.append(frame|dict(phase="pregrasp", socket_world=socket(arm.wait_observation(), pick.model)))
            group["after_tcp"] = list(verify(goal,offset))
            arm.event("mobile_sparse_frame_captured", group=i, image=n, offset_m=offset,
                      evidence=frame)
    journal.update(completed=True, ended_ns=budget(), final=list(verify(origin,0.)))
    save(store, journal)
    arm.event("mobile_sparse_capture_done", site=row["site"], model=pick.model,
              frames=sum(len(g["frames"]) for g in journal["groups"]), receipt=str(store))
    raise RuntimeError(STOP)


def capture_actor(parent, out, cfg):
    class ObserveOnly(parent):
        def execute(self, action):
            if action != Action.PREGRASP:
                raise RuntimeError("This private branch cannot execute a grasp or leave pregrasp")
            return super().execute(action)

        def observe(self, step, suffix="", after=None):
            if self.phase == "pregrasp":
                collect(self, out, cfg)
                raise RuntimeError("A capture must stop before issuing any task action")
            return super().observe(step, suffix, after)

    return ObserveOnly


def worker(case):
    cfg = read(case/"protocol.json")
    if cfg.get("observation_capture") != SCHEMA:
        raise ValueError("Use one locked analysis-only capture")
    original = native.reference.live.actor

    def actor(*args):
        return capture_actor(original(*args), args[2], cfg)

    with patch.object(native.reference.live, "actor", actor):
        native.worker(case)


def validate_events(history, site, complete):
    motions = [e["action"] for e in history if e["event"] == "task_action_executed"]
    bound = unique(history,"paper_visual_target_bound") or unique(history,"paper_target_preselected")
    done = unique(history,"mobile_sparse_capture_done")
    if (motions not in ([],["PREGRASP"]) or any(e["event"] in ("preclose_rank", "stem_detached_from_tree",
            "stem_contacts_confirmed") for e in history) or
            (complete and (motions != ["PREGRASP"] or not bound or not done or bound["site"] != site or
                           done["site"] != site or bound["model"] != done["model"])) or
            (not complete and done is not None)):
        raise ValueError("Capture trace left its original target or observation-only boundary")
    return done


def audit_shots(journal, row, signed):
    if journal["schema"] != SCHEMA or (journal["tree"],journal["site"]) != (row["tree"],row["site"]):
        raise ValueError("Frame receipt does not belong to the registered physical station")
    origin = np.asarray(journal["origin"])
    base = journal["body"]
    axis = Rotation.from_quat(origin[3:]).apply([0.,1.,0.])
    plan = positions(row["tree"])
    boundary = journal["began_ns"]
    previous = None
    groups = []
    if len(journal["groups"]) != len(plan) or not journal["completed"]:
        raise ValueError("Only complete signed center, shift and restored groups contribute to the paired bank")
    for i, ((offset,n), g) in enumerate(zip(plan,journal["groups"],strict=True)):
        q = origin.copy()
        q[:3] += offset*axis
        move = g["move"]
        if (g["index"] != i or g["offset_m"] != offset or len(g["frames"]) != n or
                not np.array_equal(g["commanded"],q) or
                (i == 0 and move is not None) or (i > 0 and (move is None or move["points"] < 2 or
                 not boundary < move["began_ns"] < move["ended_ns"] < g["frames"][0]["matched_ns"][0]))):
            raise ValueError("A measured pose is not from its preregistered signed arm motion")
        record = journal|dict(context=dict(jaw_offset_m=offset),origin=q.tolist())
        views = [extract(s,q,record,signed) for s in g["frames"]]
        pairs = [measured_pair(a,b,record) for a,b in zip(views,views[1:])]
        for frame in views:
            t = int(frame["depth_ns"])
            if not boundary < t or (previous is not None and any(int(frame[k])-s < MIN_SPACING_NS
                   for k,s in zip(("depth_ns","overview_ns"),previous,strict=True))):
                raise ValueError("No new synchronized wrist evidence at the correct simulated time")
            boundary, previous = t, [t,int(frame["overview_ns"])]
        if not comparable(g["after_tcp"],base,q,base):
            raise ValueError("The checked open-wrist pose moved during the exposure")
        cells = [int(near(f["wrist_depth_m"][DEPTH_ROI]).sum()) for f in views]
        groups.append(dict(index=i, offset_m=offset, geometric_label=direction(offset).name, raw=g["frames"],
                           near_cells=cells, measured_pairs=pairs))
    if (not comparable(journal["final"],base,origin,base) or
            not boundary <= journal["ended_ns"] <= journal["began_ns"]+SIM_NS):
        raise ValueError("The open tool did not return to the registered pose within the capture budget")
    return groups


def audit(root):
    path, p = root/"roster.json", read(root/"roster.json")
    if p["schema"] != SCHEMA:
        raise ValueError("Not a closed private capture registry")
    native_record = root/"mobility_audit.json"
    # Use the existing mission and mobility verifier, with the capture roster mounted in place only for its read.
    reader = native.reference.read

    def audit_read(file):
        doc = reader(file)
        return doc|dict(schema=native.reference.SCHEMA) if file == path else doc

    with patch.object(native.reference,"read",audit_read):
        native.reference.audit(root,native_record)
    raw = read(native_record)
    signed = raw["inputs"] | fingerprints([path,native_record,Path(__file__)])
    rows = []
    for r in raw["rows"]:
        trial = root/r["id"]/"trial"
        shots, harvest = trial/"sparse_capture.json", trial/"harvest.json"
        journal = read(shots) if shots.is_file() else None
        h = read(harvest) if harvest.is_file() else {"events": [],"harvested": []}
        ok = bool(journal and journal["completed"])
        done = validate_events(h["events"],r["site"],ok)
        if r["full"] or h["harvested"]:
            raise ValueError("An observation trial cannot count as harvested")
        groups = []
        if ok:
            m = r.get("mobility") or {}
            if (STOP not in (r["error"] or "") or not m.get("mobile_to_pickup") or
                    not (m.get("rest") or {}).get("evidence",{}).get("passed")):
                raise ValueError("A recorded group lacks the actual guarded drive and rest")
            signed |= fingerprints([shots,harvest,trial/"mission.json"])
            groups = audit_shots(journal,r,signed)
            evidence = [(g["index"],i,f["path"],f["sha256"]) for g in groups for i,f in enumerate(g["raw"])]
            events = [(e["group"],e["image"],e["evidence"]["path"],e["evidence"]["sha256"])
                      for e in h["events"] if e["event"] == "mobile_sparse_frame_captured"]
            if done["frames"] != len(evidence) or events != evidence:
                raise ValueError("Recorded and announced exposures do not match")
        rows.append(dict(id=r["id"],tree=r["tree"],site=r["site"],complete=ok,groups=groups,
                         failure=None if ok else r["error"]))
    require_hashes(signed)
    save(root/"verified.json", dict(schema=SCHEMA, inputs=signed, rows=rows, pending=raw["pending"],
         scope="Measured new camera exposures only. No closure labels or completed harvests. "
               "Geometry marks signed shifts; simulator state is not emitted as a policy input."))
    print(json.dumps(dict(rows=[dict(id=r["id"], complete=r["complete"], failure=r["failure"],
        frames=sum(len(g["raw"]) for g in r["groups"]), minimum=min((n for g in r["groups"] for n in g["near_cells"]),default=None))
        for r in rows],pending=len(raw["pending"]))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze","record","worker","audit"))
    p.add_argument("--root", required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--source", nargs="+", type=lambda s: Path(s).resolve())
    p.add_argument("--protected", type=lambda s: Path(s).resolve())
    p.add_argument("--limit", type=int, default=4)
    a = p.parse_args()
    if a.command == "freeze":
        if not a.source or a.protected is None:
            p.error("Provide measured development station locks and the protected evaluation roster")
        freeze(a.source,a.protected,a.root)
    elif a.command == "record":
        with patch.object(native.reference.tolerance.cross,"__spec__",__spec__):
            native.reference.tolerance.cross.record(a.root,a.limit)
    elif a.command == "audit":
        audit(a.root)
    else:
        worker(a.root)
