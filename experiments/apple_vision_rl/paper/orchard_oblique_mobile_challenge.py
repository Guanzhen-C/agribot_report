"""Test the mobile observation gate under a real, shared open-wrist displacement."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import orchard_oblique_mobile as mobile
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_phase_mobile_challenge import CLOSER_M
from .stem_match_plan import pose_gap


SCHEMA = "controlled-mobile-oblique-recovery-v1"
ROLES = ("native","oblique_plus","aimed_plus")


def freeze(source, measured, root):
    lock = source/"protocol.json"
    prior, observed = read(lock),read(measured)
    if (not prior.get("launcher_only_reissue") or
            not any(r["stages"].get("full_task") and not r["stages"]["triggered"] for r in observed["rows"])):
        raise ValueError("Need an actual matched mobile completion prior to the separate view challenge")
    sources = prior["inputs"]|observed["inputs"]|fingerprints([lock,measured,Path(__file__),
            Path(__file__).with_name("orchard_phase_mobile_challenge.py"),
            Path(__file__).with_name("orchard_phase_mobile_recenter.py")])
    require_hashes(sources)
    root.mkdir(parents=True,exist_ok=False)
    jobs = []
    for role in sorted(ROLES,key=lambda a:digest(2026112148,"controlled",a)):
        j, = [q for q in prior["jobs"] if q["role"]==role and q["block"]==0]
        before = Path(j["branch"])
        branch = root/role/"aim_only"
        path = Path(f"tree_{j['tree']:03d}")/mobile.METHOD
        (branch/path).mkdir(parents=True)
        c,h,t = branch/"comparison.json",branch/path/"cohort.json",branch/path/"trial.json"
        save(c,read(before/"comparison.json")|dict(inputs=sources,view_challenge_m=CLOSER_M,controlled=SCHEMA))
        save(h,read(before/path/"cohort.json"))
        save(t,read(before/path/"trial.json")|dict(inputs=sources|fingerprints([c,h])))
        jobs.append(j | dict(id=role,branch=str(branch),inputs=fingerprints([c,h,t])))
    scope = ("Known tree, identical registered drive geometry and perception models. At the parked open-gripper "
             "stage execute a 16 mm checked approach before the first image in all roles. Neither score "
             "outputs nor legal thresholds are modified. Use a fresh checked canonical image for the original "
             "scheduler; separate from naturally occurring errors and independent tree efficacy.")
    save(root/"protocol.json",prior|dict(schema=SCHEMA,scope=scope,inputs=sources,jobs=jobs,
         shared_displacement_m=CLOSER_M,source=str(lock)))
    print(json.dumps(dict(trials=[j["role"] for j in jobs],shared_view_displacement_m=CLOSER_M)),flush=True)


@contextmanager
def installed(role):
    from . import orchard_measured_repair as measured, orchard_phase_mobile_challenge as challenge
    from .orchard_factorized_schedule import installed as schedule
    from .orchard_oblique_closed_loop import gate
    from .orchard_phase_mobile_recenter import synchronized_return

    capture = measured.gated_capture
    with schedule(mobile.SCHEDULE), synchronized_return():
        def include(base):
            # Real motion precedes the first raw camera sample, and synchronized
            # recentering is seen by the existing task before the ordinary advance.
            experiment = challenge.challenged(mobile.matched_frame(capture(base)))
            return experiment if role=="native" else gate(experiment,role)

        measured.gated_capture = include
        try:
            yield
        finally:
            measured.gated_capture = capture


def run(root, ident):
    from .orchard_wrist_reacquisition import run as native

    p = read(root/"protocol.json")
    require_hashes(p["inputs"])
    if (p["schema"]!=SCHEMA or p["shared_displacement_m"]!=CLOSER_M or
            (os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1")):
        raise RuntimeError("Use only the declared real displacement in the private simulation")
    j, = [q for q in p["jobs"] if q["id"]==ident]
    require_hashes(j["inputs"])
    where = Path(j["branch"])
    conf = read(where/"comparison.json")
    if (conf["controlled"],conf["view_challenge_m"],conf["role"])!=(SCHEMA,CLOSER_M,j["role"]):
        raise ValueError("One of the matched conditions changed")
    with installed(j["role"]):
        native(where,mobile.out_path(j))


def batch(root):
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    for job in cfg["jobs"]:
        where = mobile.out_path(job)
        exit_path = where.with_suffix(".exit.json")
        if exit_path.is_file():
            continue
        where.parent.mkdir(exist_ok=True)
        cmd = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--job",job["id"]]
        print(json.dumps(dict(id=job["id"],stage="start")),flush=True)
        with where.with_suffix(".log").open("x",buffering=1) as f:
            code = subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
        save(exit_path,dict(argv=cmd,code=code,tree=job["tree"],mode=mobile.WRIST_MODE))
        print(json.dumps(dict(id=job["id"],code=code)),flush=True)


def measure_shift(events):
    move = unique(events,"phase_challenge_position")
    if move is None:
        return None
    axis = np.asarray(move["axis"])
    before, actual, goal = map(np.asarray,(move["initial"],move["measured"],move["target"]))
    offset = actual[:3]-before[:3]
    d = float(offset@axis)
    if (abs(float(axis@axis)-1.)>1e-6 or abs(d-CLOSER_M)>.0015 or
            np.linalg.norm(offset-d*axis)>.0015 or move["request_m"]!=CLOSER_M or
            np.linalg.norm(goal[:3]-before[:3]-CLOSER_M*axis)>1e-8 or
            pose_gap(actual,before)[1]>.012 or move["begin_ns"]>=move["present_ns"]):
        raise ValueError("The acquired challenge did not execute the common checked displacement")
    return move|dict(actual_axial_m=d)


def audit(root, out):
    import torch

    from .orchard_clearance_pair_evidence import native_summary
    from .orchard_factorized_evidence import joined, planning, stages, timing, verify_role
    from .orchard_oblique_closed_loop import validate_motion
    from .orchard_phase_probe import MAX_SIM_NS
    from .orchard_schedule_evidence import forecast_evidence, scheduled_evidence
    from .orchard_terminal_live_trial import audit as terminal

    cfg = read(root/"protocol.json")
    signed = cfg["inputs"]|fingerprints([Path(__file__),root/"protocol.json"])
    require_hashes(signed)
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    survey, = read(Path(cfg["route_file"]))["rows"]
    rows = []
    for job in cfg["jobs"]:
        here, br = mobile.out_path(job), Path(job["branch"])
        end = here.with_suffix(".exit.json")
        signed |= fingerprints([end,here.with_suffix(".log")])
        n, t = (out/(job["id"]+k+".json") for k in ("_native","_terminal"))
        with native_summary() as base:
            base(br,n)
        source = read(n)
        original, = source["runs"]
        if original["view"]["directory"]!=str(here):
            raise ValueError("A raw episode path was substituted")
        signed |= source["inputs"]|fingerprints([n])
        terminal(br,n,t)
        signed |= read(t)["inputs"]|fingerprints([t])
        mission = read(here/"mission.json")
        if (mission["physical_can"] or mission["manifest"]["hpm6750_enabled"] or
                mission["manifest"]["pickup_stops"][0]["park"]!=cfg["park"]):
            raise ValueError("The isolated source plant or checked park changed")
        for n_, leg in zip(mission["navigation"],("ingress","egress")):
            if n_["reference"]!=survey[leg]["selected"]["path"]:
                raise ValueError("Unexpected driven geometry")
        h = read(here/"harvest.json")
        events = h["events"]
        if h["vla"]["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]]:
            raise ValueError("Changed pretrained action policy in a matched challenge")
        move = measure_shift(events)
        retry = validate_motion(events,job,h["vla"],signed)
        if retry and (not move or retry["initial"]["wrist_ns"]<=move["present_ns"]):
            raise ValueError("The phase trigger did not come from a new image after the real motion")
        fix = unique(events,"phase_challenge_canonical_handoff")
        f, b = forecast_evidence(events,read(br/"comparison.json"),signed)
        with verify_role(mobile.SCHEDULE):
            sch, action = scheduled_evidence(events,f,b)
        planning(events,sch,mobile.SCHEDULE)
        clocks = joined(events,signed)
        timing(events,sch,clocks)
        if f:
            if not (move and fix and fix["raw"] in f["early_frames"] and
                    f["RGBD_stamps_ns"][0]==fix["clock"]["image_ns"] and
                    fix["reference_ns"]<fix["clock"]["image_ns"]<=fix["clock"]["after_ns"]<=fix["deadline_ns"] and
                    fix["deadline_ns"]-fix["original_observation_ns"]==MAX_SIM_NS and fix["position_error_m"]<=.001 and
                    pose_gap(fix["desired"],move["initial"])[0]<=.0015 and fix["clock"]["accepted"]):
                raise ValueError("The downstream approach bypassed the original geometry and synchronization")
        assertions = stages(original,sch,clocks)
        completed = original["mobile"]["full_task"]
        if (completed and not (move and fix and action and assertions["two_exposures"]) or
                action and action["anchor_stamps_ns"]!=[q["image_ns"] for q in clocks if q["accepted"]]):
            raise ValueError("The loaded departure bypassed a real measured step")
        checked = bool(retry and retry["restored"] and fix)
        counts = assertions|dict(challenge=move is not None,triggered=retry is not None,return_handoff=checked,
                                 recovered_loaded_exit=checked and completed)
        rows.append(dict(role=job["role"],run=str(here),status=original["outcome"],error=original["mobile"].get("error"),
                         stages=counts,displacement=move,retry=retry,canonical=fix,mobile=original["mobile"]))
    save(out/"verified.json",dict(inputs=signed,rows=rows,scope=cfg["scope"],schema=SCHEMA))
    print(json.dumps([{k:v for k,v in r.items() if k in ("role","status","stages","error")} for r in rows]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run","audit"))
    for name in ("root","source","measured","output"):
        p.add_argument("--"+name,required=name=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.action=="freeze" and all((a.source,a.measured)):
        freeze(a.source,a.measured,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="run" and a.job:
        run(a.root,a.job)
    elif a.action=="audit" and a.output:
        audit(a.root,a.output)
    else:
        p.error("Provide a matched source mobile control or a registered challenge")
