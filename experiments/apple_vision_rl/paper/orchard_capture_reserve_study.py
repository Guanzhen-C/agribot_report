"""Forecast actual side-camera work before admitting a reversible observation."""

import argparse
import math
from pathlib import Path

from . import orchard_deferred_view_observations as depth, orchard_guarded_handoff as motion
from . import orchard_guarded_mobile as study
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_oblique_mobile import METHOD, out_path
from .orchard_oblique_views import CAMERA_RESERVE_S
from .orchard_phase_gate import MANAGEMENT_RESERVE_S, RESTORED_FRAME_S


SCHEMA = "measured_side_observation_reserve_v57"


def budget(seconds):
    if not seconds or not all(math.isfinite(q) and q>0 for q in seconds):
        raise ValueError("The reserve requires positive directly measured observation durations")
    # Management overhead and one 0.1 s clock publication interval are included
    # before rounding upward; this does not extend either live deadline.
    return max(CAMERA_RESERVE_S,math.ceil(10*(max(seconds)+RESTORED_FRAME_S+MANAGEMENT_RESERVE_S+.1))/10.)


def exposures(root):
    p = read(root/"protocol.json")
    cases, signed = [],{}
    for j in p["jobs"]:
        run = out_path(j)
        path = run/"harvest.json"
        require_hashes(fingerprints([run.with_suffix(".exit.json")]))
        if not path.is_file():
            continue
        h = read(path)["events"]
        out = unique(h,"phase_gate_motion",leg="out")
        seen = [r for r in h if r["event"] in ("phase_gate_vote","phase_gate_side_input_deferred")]
        if out is None or len(seen)!=2:
            continue
        stop = round(seen[-1]["sim_time"]*1e9)
        begin = out["to_ns"]
        if not begin<seen[0]["wrist_ns"]<seen[1]["wrist_ns"]<=stop:
            raise ValueError("Timing calibration needs two actual observations after the physical outward stroke")
        cases.append(dict(job=j["id"],run=str(run),out_finished_ns=begin,last_receipt_ns=stop,
                          capture_s=(stop-begin)*1e-9))
        signed |= fingerprints([path,run.with_suffix(".exit.json")])
    return cases,signed


def freeze(ground,previous,out):
    c,x = previous/"protocol.json",previous/"audited/deferred_verified.json"
    p,q = read(c),read(x)
    if p["deferred_view_schema"]!=depth.SCHEMA:
        raise ValueError("This isolated timing reissue follows the runtime side-query comparison")
    a,f = exposures(ground)
    b,g = exposures(previous)
    data = a+b
    defer, = [j for j in p["jobs"] if j["observation_arm"]=="deferred_depth"]
    if len(data)<3 or not any(r["id"]=="deferred_depth" and r["stopped"]==
            "The pregrasp observation budget has expired" for r in q["rows"]):
        raise ValueError("Require still-late side observations after comparison-only inference was deferred")
    reserve = budget([r["capture_s"] for r in data])
    signed = p["inputs"]|q["inputs"]|f|g|fingerprints([Path(__file__),c,x,ground/"protocol.json"])
    left = Path(defer["branch"])
    key = Path(f"tree_{defer['tree']:03d}")/METHOD
    old = left/"comparison.json",left/key/"cohort.json",left/key/"trial.json"
    signed |= fingerprints(old)
    require_hashes(signed)
    c0,h0,t0 = map(read,old)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    for turn in range(2):
        ident = f"b{turn}_deferred_measured_reserve"
        branch = out/ident/left.name
        (branch/key).mkdir(parents=True)
        c,h,t = branch/"comparison.json",branch/key/"cohort.json",branch/key/"trial.json"
        save(c,c0|dict(inputs=signed,camera_reserve_s=reserve,camera_reserve_schema=SCHEMA))
        save(h,h0)
        save(t,t0|dict(inputs=t0["inputs"]|fingerprints([c,h])))
        jobs.append(defer|dict(id=ident,branch=str(branch),inputs=fingerprints([c,h,t])))
    save(out/"protocol.json",p|dict(inputs=signed,jobs=jobs,camera_reserve_s=reserve,camera_reserve_schema=SCHEMA,
         exposure_timing=data,clock_allowance_s=MANAGEMENT_RESERVE_S+.1,
         scope="Post-diagnostic measured camera reserve on the same admitted central-leader route. "
               "Candidate ranking and admission account for real stationary sensing work; no new time allowance."))


def run(root,ident):
    p = read(root/"protocol.json")
    reserve = p["camera_reserve_s"]
    require_hashes(p["inputs"])
    if p["camera_reserve_schema"]!=SCHEMA or reserve!=budget([q["capture_s"] for q in p["exposure_timing"]]):
        raise ValueError("The predeclared reserve changed")
    original = motion.CAMERA_RESERVE_S
    motion.CAMERA_RESERVE_S = reserve
    try:
        depth.run(root,ident)
    finally:
        motion.CAMERA_RESERVE_S = original


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","ground","previous","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.ground,a.previous,a.root)
    elif a.command=="batch":
        study.__spec__ = __spec__
        study.batch(a.root)
    elif a.command=="run":
        run(a.root,a.job)
    else:
        depth.audit(a.root,a.output)
