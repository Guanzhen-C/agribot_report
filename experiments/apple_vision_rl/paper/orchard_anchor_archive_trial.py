"""Compare lossless anchor archives under the same native observation deadline."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time
from types import FunctionType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from . import orchard_measured_stop_native as native
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .orchard_anchor_route_bank import T_SIM_NS, T_WALL_NS


SCHEMA = "lossless-anchor-archive-timed-native-v101"
PARK = "t63009_003"
POLICIES = ("learned_contact", "calibrated_cylinder")
MODES = ("deflated", "stored")
FORMATS = dict(zip(MODES,(ZIP_DEFLATED, ZIP_STORED),strict=True))
FRAMES = tuple(f"anchor_{i}.npz" for i in range(3))
VETO = "RuntimeError: Unchanged observation horizon has insufficient time"
FIELDS = {"wrist_rgb", "wrist_depth_m", "overview_rgb", "wrist_rgb_ns", "depth_ns", "overview_ns", "joint_ns",
          "joint_names", "joints", "tcp_in_base", "base_in_world", "measured_base_speed", "measured_base_yaw_rate"}


def order():
    for block in (1, 2):
        policies = POLICIES if block == 1 else POLICIES[::-1]
        for i, policy in enumerate(policies):
            for mode in (MODES if i == 0 else MODES[::-1]):
                yield block, policy, mode


def freeze(prior, out):
    from . import approach_trial

    lock, verified = prior/"roster.json", prior/"verified.json"
    p, v = read(lock), read(verified)
    if (p.get("development") != native.SCHEMA or v["pending"] or len(v["rows"]) != 6 or
            (T_SIM_NS,T_WALL_NS) != (8_000_000_000,12_000_000_000)):
        raise ValueError("Use the complete V100 development comparison and its original deadlines")
    selected = {}
    signed = p["inputs"] | v["inputs"] | fingerprints([lock,verified,Path(__file__),Path(approach_trial.__file__),
        Path(native.__file__),Path(native.reference.__file__),Path(native.reference.live.__file__)])
    for policy in POLICIES:
        row, = (r for r in v["rows"] if r["park_id"] == PARK and r["policy"] == policy)
        path = prior/row["id"]/"protocol.json"
        cfg = read(path)
        passed_rest = row["mobility"]["rest"]["evidence"]["passed"]
        if (row["error"] != VETO or not passed_rest or row.get("decision") or cfg["case"] not in p["cases"] or
                tuple(cfg["trim_menu_m"]) != native.reference.MENU_M):
            raise ValueError("The assigned template was not the original timed pre-close veto")
        selected[policy] = path,cfg
        signed |= cfg["inputs"] | fingerprints([path,Path(cfg["stationary"])])
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    cases, files = [], []
    for block,policy,mode in order():
        src,cfg = selected[policy]
        row = cfg["case"] | dict(id=f"{PARK}_{policy}_{mode}_{block}", block=block,archive_mode=mode,source=str(src))
        dest = out/row["id"]/"protocol.json"
        dest.parent.mkdir()
        save(dest,cfg|dict(case=row, archive_schema=SCHEMA, deadline_ns=[T_SIM_NS,T_WALL_NS], inputs=signed))
        cases.append(row)
        files.append(dest)
    save(out/"roster.json",dict(schema=native.reference.SCHEMA,development=native.SCHEMA,archive_schema=SCHEMA,
        cases=cases,inputs=signed|fingerprints(files),parks={PARK:p["parks"][PARK]},methods=list(POLICIES),
        prior=str(prior),scope="Matched development timing experiment, not an independent fruit or ranker efficacy test. "
        "Repeat both original policies in alternating order. Only the lossless anchor encoding changes."))
    print(json.dumps(dict(cases=[r["id"] for r in cases])),flush=True)


def timed_snapshot(original, trial, mode):
    """Run exactly the registered snapshot with an injected writer, not a new sensor path."""
    write = {"deflated":np.savez_compressed,"stored":np.savez}[mode]

    def capture(pick, path, dest, after):
        if path.parent != trial or path.name not in FRAMES:
            return original(pick,path,dest,after)
        times = []

        def array_writer(target, **arrays):
            if target != path or set(arrays) != FIELDS:
                raise ValueError("Archive writer saw a different raw-snapshot schema or destination")
            start = time.perf_counter_ns()
            write(target,**arrays)
            times.append(time.perf_counter_ns()-start)

        # This scoped invocation does not change NumPy or the original signed module's globals.
        local_np = SimpleNamespace(linalg=np.linalg,savez_compressed=array_writer)
        snapshot = FunctionType(original.__code__,original.__globals__|{"np":local_np},closure=original.__closure__)
        start = time.perf_counter_ns()
        receipt = snapshot(pick,path,dest,after)
        elapsed = time.perf_counter_ns()-start
        duration, = times
        pick.arm.event("native_anchor_archive", path=str(path), mode=mode, bytes=path.stat().st_size,
                       sha256=receipt["sha256"], matched_ns=receipt["matched_ns"],
                       serialize_ns=duration, snapshot_ns=elapsed)
        return receipt
    return capture


def worker(case):
    from . import approach_trial

    cfg = read(case/"protocol.json")
    row = cfg["case"]
    if (cfg.get("archive_schema") != SCHEMA or cfg["deadline_ns"] != [T_SIM_NS,T_WALL_NS] or row["park_id"] != PARK or
            row["id"] != case.name or (row["block"],row["policy"],row["archive_mode"]) not in set(order())):
        raise ValueError("Only use the registered private native timing test")
    require_hashes(cfg["inputs"])
    with patch.object(approach_trial,"snapshot",timed_snapshot(approach_trial.snapshot,case/"trial",row["archive_mode"])):
        native.worker(case)


def raw_receipts(trial, events, mode):
    rows = [e for e in events if e["event"] == "native_anchor_archive"]
    paths = [trial/n for n in FRAMES if (trial/n).is_file()]
    if [str(p) for p in paths] != [r["path"] for r in rows] or [p.name for p in paths] != list(FRAMES[:len(paths)]):
        raise ValueError("Native anchors and the capture-time receipts must form the same ordered prefix")
    previous = (0,0)
    for path, r in zip(paths,rows,strict=True):
        stamps = tuple(r["matched_ns"])
        if (path.is_symlink() or r["mode"] != mode or r["sha256"] != file_hash(path) or r["bytes"] != path.stat().st_size or
                not 0 < r["serialize_ns"] <= r["snapshot_ns"] or any(a <= b for a,b in zip(stamps,previous,strict=True))):
            raise ValueError("The archive receipt does not match a new lossless anchor")
        with ZipFile(path) as archive:
            members = archive.infolist()
            if (len(members) != len(FIELDS) or {m.filename for m in members} != {f+".npy" for f in FIELDS} or
                    any(m.compress_type != FORMATS[mode] for m in members) or archive.testzip() is not None):
                raise ValueError("Archive method or byte integrity differs from its assignment")
        with np.load(path,allow_pickle=False) as a:
            if (int(a["depth_ns"]),int(a["overview_ns"])) != stamps:
                raise ValueError("The raw sensor timing differs from the live archive receipt")
        previous = stamps
    return rows


def budget_receipts(events):
    rows = [e for e in events if e["event"] == "native_observation_budget"]
    if [r["segment"] for r in rows] != [-1,0,1,2][:len(rows)]:
        raise ValueError("Native observation stages were reordered")
    for r in rows:
        slack = T_SIM_NS*1e-9-r["elapsed_s"]-r["reserve_s"]
        if not math.isclose(slack,r["slack_s"],abs_tol=1e-10):
            raise ValueError("Recorded slack does not reproduce under the original simulated deadline")
    for e in events:
        if e["event"] == "tolerance_terminal_goal" and e["horizon_ns"] != T_SIM_NS:
            raise ValueError("Terminal dispatch changed the observation deadline")
    return rows


def summarize(rows):
    groups = {}
    for mode in MODES:
        values = [r for r in rows if r["mode"] == mode]
        images = [e["serialize_ns"]*1e-6 for r in values for e in r["anchors"]]
        groups[mode] = dict(attempts=len(values),stages=dict(Counter(r["stage"] for r in values)),
            anchors=len(images),median_serialize_ms=statistics.median(images) if images else None,
            ranked=sum(r["reached_rank"] for r in values),loaded=sum(r["full"] for r in values))
    return groups


def audit(root, name):
    path = root/"roster.json"
    p = read(path)
    if (p.get("archive_schema") != SCHEMA or [(r["block"],r["policy"],r["archive_mode"]) for r in p["cases"]] != list(order())):
        raise ValueError("Use the complete paired timing schedule")
    shared = root/f"{name}_native.json"
    native.reference.audit(root,shared)
    a = read(shared)
    signed = a["inputs"] | fingerprints([path,shared,Path(__file__)])
    rows = []
    for r in a["rows"]:
        trial = Path(r["run"])
        h = trial/"harvest.json"
        events = read(h)["events"] if h.is_file() else []
        anchors = raw_receipts(trial,events,r["archive_mode"])
        budgets = budget_receipts(events)
        stage = "time_veto" if r["error"] == VETO else r["decision_stage"]
        if r.get("decision") is not None and (len(anchors)<2 or len(budgets)!=4):
            raise ValueError("The admitted rank has no original timed input proof")
        rows.append(dict(id=r["id"], policy=r["policy"], mode=r["archive_mode"], block=r["block"],stage=stage,
                         anchors=anchors,budget=budgets,reached_rank=bool(r.get("decision")),full=r["full"],error=r["error"]))
    require_hashes(signed)
    summary = summarize(rows)
    save(root/f"{name}.json",dict(schema=SCHEMA,inputs=signed,rows=rows,pending=a["pending"],summary=summary,
         scope="A matched timing comparison on a known development station. Distinguish realized archive cost, "
               "admission at 8 s/12 s, and observed same-fruit custody. Repeated starts are not new trees."))
    print(json.dumps(dict(timing=summary,pending=len(a["pending"]))),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker","audit"))
    parser.add_argument("--root",required=True,type=lambda v:Path(v).resolve())
    parser.add_argument("--prior",type=lambda v:Path(v).resolve())
    parser.add_argument("--limit",type=int,default=4)
    parser.add_argument("--audit-name",default="verified")
    args = parser.parse_args()
    if args.command == "freeze":
        if args.prior is None:
            parser.error("Provide the locked V100 native comparison")
        freeze(args.prior,args.root)
    elif args.command == "record":
        with patch.object(native.reference.tolerance.cross,"__spec__",__spec__):
            native.reference.tolerance.cross.record(args.root,args.limit)
    elif args.command == "audit":
        audit(args.root,args.audit_name)
    else:
        worker(args.root)
