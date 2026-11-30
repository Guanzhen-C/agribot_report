"""Require actual wrist observations at or after the selected stable body packet."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_anchor_stability_trial as stability
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "causal-rolling-native-anchor-stability-v104"


def select_camera(original, body_ns, examined, match_view):
    def match(stamp):
        gap = stamp-body_ns
        if not 0 <= gap <= stability.WRIST_GAP_NS:
            examined["outside"] += 1
            examined["rejected_min_ns"] = min(examined.get("rejected_min_ns",stamp),stamp)
            examined["rejected_max_ns"] = max(examined.get("rejected_max_ns",stamp),stamp)
            return False
        return match_view is None or match_view(stamp)
    return original(match)


def causal_snapshot(prepare):
    def wrap(original, trial, mode):
        now = prepare(original,trial,mode)

        def capture(pick,path,dest,after):
            if path.parent!=trial or path.name not in stability.archive.FRAMES:
                return now(pick,path,dest,after)
            arm = pick.arm
            base = arm.fresh_wrist
            details = {"outside":0}

            def synchronized(match_view=None):
                # The original snapshot has just returned from its stopped-body read;
                # no callbacks run between that read and entry into fresh_wrist.
                body = round(float(arm.observation["stamp"])*1e9)
                details["body_ns"] = body
                rgb,depth,wrist = select_camera(base,body,details,match_view)
                details["depth_ns"] = wrist
                return rgb,depth,wrist

            try:
                with patch.object(arm,"fresh_wrist",synchronized):
                    receipt = now(pick,path,dest,after)
            except Exception as err:
                arm.event("native_anchor_clock_window",path=str(path),passed=False,
                          reason=f"{type(err).__name__}: {err}",**details)
                raise
            arm.event("native_anchor_clock_window",path=str(path),passed=True,**details)
            return receipt
        return capture
    return wrap


def freeze(timing, prior, out):
    ret = prior/"verified.json"
    proof = read(ret)
    if (proof["schema"] != stability.SCHEMA or proof["pending"] or len(proof["rows"])!=4 or
            not any("time envelope" in (r["error"] or "") for r in proof["rows"])):
        raise ValueError("Keep the complete initial timing and sensor-admission experiment")
    additional = proof["inputs"] | fingerprints([ret,Path(__file__)])
    require_hashes(additional)
    with (patch.object(stability,"SCHEMA",SCHEMA),
          patch.object(stability,"fingerprints",lambda files: fingerprints(files)|additional)):
        stability.freeze(timing,out)
    save(out/"clock_contract.json",dict(schema=SCHEMA,source=str(ret),window_ns=stability.WRIST_GAP_NS,
         note="Same frozen cases, fresh stability and exact original wrist/overview/joint rules. Both variants "
              "add a common causal view check: select a new wrist frame at or after the body packet."))


def worker(case):
    clock = read(case.parent/"clock_contract.json")
    if clock["schema"]!=SCHEMA or clock["window_ns"]!=stability.WRIST_GAP_NS:
        raise ValueError("Use the locked same-clock sensor admission")
    prepare = stability.prepared_snapshot
    with (patch.object(stability,"SCHEMA",SCHEMA),
          patch.object(stability,"prepared_snapshot",causal_snapshot(prepare))):
        stability.worker(case)


def audit(root):
    with patch.object(stability,"SCHEMA",SCHEMA):
        stability.audit(root)
    primary = root/"verified.json"
    proof = read(primary)
    native = read(root/"verified_native.json")
    clocks = {}
    for row, origin in zip(proof["rows"],native["rows"],strict=True):
        if row["id"]!=origin["id"]:
            raise ValueError("Clock proof and native disposition do not describe the same assignment")
        h = Path(origin["run"])/"harvest.json"
        events = read(h)["events"] if h.is_file() else []
        accepted = [e for e in events if e["event"]=="native_anchor_clock_window" and e["passed"]]
        if len(accepted)!=len(row["proof"]):
            raise ValueError("Each accepted wrist frame needs its original selected body and timing trace")
        for a,b in zip(row["proof"],accepted,strict=True):
            if (b["body_ns"]!=a["samples"][-1]["ns"] or b["depth_ns"]!=a["matched_ns"][0] or
                    b["path"]!=a["path"] or not 0<=b["depth_ns"]-b["body_ns"]<=stability.WRIST_GAP_NS):
                raise ValueError("Causal camera matching cannot be reproduced")
        clocks[row["id"]] = [e for e in events if e["event"]=="native_anchor_clock_window"]
    signed = proof["inputs"]|fingerprints([primary,root/"clock_contract.json",Path(__file__)])
    require_hashes(signed)
    save(root/"verified_clocks.json",dict(inputs=signed,rows=clocks,pending=proof["pending"],
         scope="Actual sensor stamp filtering and retained original guard decisions; no replay or substituted image."))
    print(json.dumps({r:[dict(kept=e["passed"],skew_ns=e.get("depth_ns",0)-e.get("body_ns",0),rejected=e["outside"])
                        for e in v] for r,v in clocks.items()}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker","audit"))
    for k in ("root","timing","prior"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--limit",type=int,default=4)
    a = p.parse_args()
    if a.command=="freeze":
        if a.timing is None or a.prior is None:
            p.error("Both original timing and completed first stationary receipts are needed")
        freeze(a.timing,a.prior,a.root)
    elif a.command=="record":
        with patch.object(stability.native.reference.tolerance.cross,"__spec__",__spec__):
            stability.native.reference.tolerance.cross.record(a.root,a.limit)
    elif a.command=="audit":
        audit(a.root)
    else:
        worker(a.root)
