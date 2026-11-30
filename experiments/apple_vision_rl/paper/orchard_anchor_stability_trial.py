"""Compare anchor acquisition with a continuous, fresh stationary observation proof."""

import argparse
from collections import Counter, deque
import copy
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np

from . import orchard_anchor_archive_trial as archive
from . import orchard_measured_stop_native as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_match_plan import BASE_MATCH_M, BASE_MATCH_RAD, comparable, pose_gap


SCHEMA = "rolling-native-anchor-stability-v103"
MODES = ("reset", "rolling")
ORDER = ((archive.POLICIES[0], MODES[0]), (archive.POLICIES[0], MODES[1]),
         (archive.POLICIES[1], MODES[1]), (archive.POLICIES[1], MODES[0]))
SOURCE = "gazebo_object_pose_manipulation_baseline_not_visual_detection"
SPAN_NS, GAP_NS, WRIST_GAP_NS, WALL_AGE_NS = 300_000_000, 190_000_000, 225_000_000, 1_500_000_000
MAX_SPEED, MAX_YAW = .035, .05


def valid_packet(p, base):
    pose = p["pose"]
    if (p["source"] != SOURCE or not p["parked"] or not p["free"] or not p["complete"] or
            p["ns"] <= 0 or len(pose) != 7 or not np.isfinite([*pose,p["speed"],p["yaw"]]).all() or
            np.linalg.norm(pose[3:]) < 1e-8 or not 0 <= p["speed"] <= MAX_SPEED or abs(p["yaw"]) > MAX_YAW or
            not 0 <= p["received_ns"]-p["joint_ns"] <= WALL_AGE_NS):
        return False
    delta, turn = pose_gap(pose,base)
    return delta <= BASE_MATCH_M and turn <= BASE_MATCH_RAD


class Window:
    def __init__(self, base, goal):
        self.base = list(base)
        self.goal = list(goal)
        self.rows = deque(maxlen=512)
        self.generation = 0

    def offer(self, packet):
        if not valid_packet(packet,self.base):
            self.rows.clear()
            self.generation += 1
            return
        if self.rows:
            old = self.rows[-1]
            gap = packet["ns"]-old["ns"]
            if gap < 0 or gap > GAP_NS or packet["received_ns"]-old["received_ns"] > WALL_AGE_NS:
                self.rows.clear()
                self.generation += 1
            elif gap == 0:
                self.rows.pop()
        self.rows.append(packet)

    def proof(self, floor_ns, now_ns):
        if not self.rows:
            return None
        rows = list(self.rows)
        last = rows[-1]
        if last["ns"] <= floor_ns or not 0 <= now_ns-last["received_ns"] <= WALL_AGE_NS:
            return None
        for i in range(len(rows)-2,-1,-1):
            if last["ns"]-rows[i]["ns"] >= SPAN_NS-1:
                out = rows[i:]
                return out if len(out)>=3 else None
        return None


def record_packet(arm, window):
    from agribot_hil_apple.harvest import FINGERS, JOINTS

    body = arm.observation
    if body is None:
        return
    stamp = float(body["stamp"])
    window.offer(dict(ns=round(stamp*1e9) if math.isfinite(stamp) else 0, received_ns=round(arm.received*1e9),
        joint_ns=round(arm.joint_receipt*1e9), pose=body["base_in_world"], speed=body["base_speed"],
        yaw=body["base_yaw_rate"],source=body["source"],parked=arm.parking_engaged,free=arm.transit_status is False,
        complete=all(name in arm.joints for name in JOINTS+FINGERS)))


def tracked_observer(original):
    def observe(arm, msg):
        original(arm,msg)
        window = getattr(arm,"_anchor_window",None)
        if window is not None:
            record_packet(arm,window)
    return observe


def tracked_pose_factory(original):
    def build(*args):
        class WithReceipts(original(*args)):
            def verified_pose(self,goal,base):
                arm = self.arm
                window = Window(base,goal)
                arm._anchor_window = window
                record_packet(arm,window)
                try:
                    return super().verified_pose(goal,base)
                except BaseException:
                    arm._anchor_window = None
                    raise
        return WithReceipts
    return build


def wait_fresh(arm, window, floor):
    import rclpy

    deadline = time.monotonic()+10.
    while time.monotonic()<deadline:
        rclpy.spin_once(arm,timeout_sec=.05)
        now = time.monotonic_ns()
        seq = window.proof(floor,now)
        if seq is None or now-round(arm.joint_receipt*1e9)>WALL_AGE_NS:
            continue
        body = arm.observation
        if (not arm.parking_engaged or arm.transit_status is not False or
                round(float(body["stamp"])*1e9) != seq[-1]["ns"] or body["base_in_world"]!=seq[-1]["pose"]):
            raise RuntimeError("The live body packet no longer agrees with the continuous stopped window")
        return copy.deepcopy(body)
    raise TimeoutError("No fresh physical observation extends the continuous stopped window")


def check_anchor(path, selected, window):
    with np.load(path,allow_pickle=False) as raw:
        wrist = int(raw["depth_ns"])
        if (not 0 <= wrist-selected["ns"] <= WRIST_GAP_NS or
                raw["base_in_world"].tolist() != selected["pose"] or
                float(raw["measured_base_speed"]) != selected["speed"] or float(raw["measured_base_yaw_rate"]) != selected["yaw"] or
                not comparable(raw["tcp_in_base"],raw["base_in_world"],window.goal,window.base)):
            raise RuntimeError("Fresh pre-action snapshot is outside its measured pose or time envelope")


def prepared_snapshot(original, trial, mode):
    timed = archive.timed_snapshot(original,trial,"stored")

    def capture(pick,path,dest,after):
        if path.parent!=trial or path.name not in archive.FRAMES:
            return original(pick,path,dest,after)
        arm = pick.arm
        window = getattr(arm,"_anchor_window",None)
        if window is None or not np.array_equal(window.goal[:3],dest):
            raise RuntimeError("An anchor may only use its immediately preceding native verified pose")
        floor = round(float(arm.observation["stamp"])*1e9)
        base_wait = arm.wait_observation
        records = []

        def body_context():
            start = time.perf_counter_ns()
            body = base_wait() if mode=="reset" else wait_fresh(arm,window,floor)
            end = time.perf_counter_ns()
            checked_at = time.monotonic_ns()
            proof = window.proof(floor,checked_at)
            if proof is None or round(float(body["stamp"])*1e9)!=proof[-1]["ns"] or body["base_in_world"]!=proof[-1]["pose"]:
                raise RuntimeError("Anchor body observation lacks a newly advanced, continuous interval")
            records.append((proof,window.generation,end-start,checked_at))
            return body

        try:
            with patch.object(arm,"wait_observation",body_context):
                receipt = timed(pick,path,dest,after)
            (proof,generation,elapsed,checked_at), = records
            if generation!=window.generation or not arm.parking_engaged or arm.transit_status is not False:
                raise RuntimeError("Parked stability changed before the wrist snapshot was confirmed")
            check_anchor(path,proof[-1],window)
            arm.event("native_shared_stability",path=str(path),mode=mode,sha256=receipt["sha256"],floor_ns=floor,
                samples=proof,base=window.base,goal=window.goal,wait_ns=elapsed,checked_at_ns=checked_at,
                matched_ns=receipt["matched_ns"])
            return receipt
        finally:
            arm._anchor_window = None
    return capture


def freeze(timing,out):
    from agribot_hil_apple import harvest
    from . import approach_trial

    source, verified = timing/"roster.json", timing/"verified.json"
    cfg, results = read(source),read(verified)
    if cfg.get("archive_schema")!=archive.SCHEMA or results["pending"] or len(results["rows"])!=8:
        raise ValueError("Use the complete original eight lossless archive trials")
    signed = cfg["inputs"]|results["inputs"]|fingerprints([source,verified,Path(__file__),Path(harvest.__file__),
                         Path(approach_trial.__file__),Path(archive.__file__),Path(native.reference.live.__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False,parents=True)
    cases,files = [],[]
    for policy,mode in ORDER:
        past, = (r for r in cfg["cases"] if (r["policy"],r["archive_mode"],r["block"]) == (policy,"stored",1))
        path = timing/past["id"]/"protocol.json"
        settings = read(path)
        row = past|dict(id=f"{archive.PARK}_{policy}_{mode}",stable_mode=mode,source=str(path))
        file = out/row["id"]/"protocol.json"
        file.parent.mkdir()
        save(file,settings|dict(case=row,shared_stability=SCHEMA,inputs=signed|fingerprints([path])))
        cases.append(row)
        files.append(file)
    save(out/"roster.json",dict(schema=native.reference.SCHEMA,development=native.SCHEMA,shared_stability=SCHEMA,
        cases=cases,inputs=signed|fingerprints(files),parks=cfg["parks"],methods=list(archive.POLICIES),
        scope="Compare restarting the body-stability wait and a continuous same-pose receipt. Both get a new body "
              "packet, the original independent measured dock check and the same fresh wrist/joint collection. "
              "Both use uncompressed NPZ, original 8 s simulation/12 s wall, unchanged motion and all closure guards."))
    print(json.dumps(dict(cases=[r["id"] for r in cases])),flush=True)


def worker(case):
    from agribot_hil_apple.harvest import Harvester
    from . import approach_trial

    p = read(case/"protocol.json")
    r = p["case"]
    if (p.get("shared_stability") != SCHEMA or r["id"] != case.name or r["park_id"] != archive.PARK or
            (r["policy"],r["stable_mode"]) not in ORDER or p["deadline_ns"] != [8_000_000_000,12_000_000_000]):
        raise ValueError("Use the registered development-only continuous stability comparison")
    require_hashes(p["inputs"])
    live = native.reference.live
    with (patch.object(Harvester,"observe",tracked_observer(Harvester.observe)),
          patch.object(live,"actor",tracked_pose_factory(live.actor)),
          patch.object(approach_trial,"snapshot",prepared_snapshot(approach_trial.snapshot,case/"trial",r["stable_mode"]))):
        native.worker(case)


def receipt(path, row, anchor, mode):
    if (row["mode"]!=mode or row["path"]!=anchor["path"] or row["sha256"]!=anchor["sha256"] or
            row["matched_ns"]!=anchor["matched_ns"] or not 0<row["wait_ns"]<=anchor["snapshot_ns"]):
        raise ValueError("Unmatched stationary proof and original archive")
    w = Window(row["base"],row["goal"])
    rows = row["samples"]
    for p in rows:
        w.offer(p)
    seq = w.proof(row["floor_ns"],row["checked_at_ns"])
    if seq != rows:
        raise ValueError("Recorded body history does not reproduce a continuous fresh interval")
    check_anchor(path,seq[-1],w)


def audit(root):
    path = root/"roster.json"
    p = read(path)
    if p.get("shared_stability") != SCHEMA or [(r["policy"],r["stable_mode"]) for r in p["cases"]]!=list(ORDER):
        raise ValueError("Use the matched stationary-proof schedule")
    shared = root/"verified_native.json"
    native.reference.audit(root,shared)
    a = read(shared)
    signed = a["inputs"]|fingerprints([path,shared,Path(__file__)])
    rows = []
    for r in a["rows"]:
        trial = Path(r["run"])
        events = read(trial/"harvest.json")["events"] if (trial/"harvest.json").is_file() else []
        anchor = archive.raw_receipts(trial,events,"stored")
        budget = archive.budget_receipts(events)
        proof = [e for e in events if e["event"]=="native_shared_stability"]
        if (len(proof)>len(anchor) or len(anchor)-len(proof)>1 or
                r.get("decision") is not None and len(proof)<2 or r.get("native_ramp") and len(proof)!=3):
            raise ValueError("Native actions lack their complete original authority and stability proof")
        for b,c in zip(anchor,proof):
            receipt(Path(b["path"]),c,b,r["stable_mode"])
        rows.append(dict(id=r["id"],policy=r["policy"],mode=r["stable_mode"],proof=proof,budget=budget,
                         stage=r["decision_stage"],contact=r["contact"],full=r["full"],error=r["error"]))
    require_hashes(signed)
    summary = {}
    for mode in MODES:
        planned = [r for r in rows if r["mode"]==mode]
        observed = [b["wait_ns"]*1e-6 for r in planned for b in r["proof"]]
        summary[mode] = dict(cases=len(planned),anchors=len(observed),stages=dict(Counter(r["stage"] for r in planned)),
            median_body_wait_ms=statistics.median(observed) if observed else None,
            verified_contacts=sum(r["contact"] is True for r in planned),full=sum(r["full"] for r in planned))
    save(root/"verified.json",dict(schema=SCHEMA,inputs=signed,summary=summary,rows=rows,pending=a["pending"],
        scope="New cold simulations, not identical observations or a statistical ranker comparison. "
              "A faster wait is accepted only with actual fresh continuous evidence and unchanged native authority."))
    print(json.dumps(dict(summary=summary,pending=len(a["pending"]))),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker","audit"))
    parser.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    parser.add_argument("--timing",type=lambda s:Path(s).resolve())
    parser.add_argument("--limit",type=int,default=4)
    args = parser.parse_args()
    if args.command=="freeze":
        if args.timing is None:
            parser.error("Provide the complete V101 timing bank")
        freeze(args.timing,args.root)
    elif args.command=="record":
        with patch.object(native.reference.tolerance.cross,"__spec__",__spec__):
            native.reference.tolerance.cross.record(args.root,args.limit)
    elif args.command=="audit":
        audit(args.root)
    else:
        worker(args.root)
