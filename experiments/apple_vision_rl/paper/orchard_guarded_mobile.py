"""Drive, recover and audit the original harvest with a bounded experimental handoff."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import orchard_oblique_mobile as mobile
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_branch_view_capture import N_SIDES
from .orchard_branch_view_design import DESIGN_ADVANCE_M
from .orchard_canonical_evidence_fit import decision, scalar
from .orchard_canonical_observability import action_features, descriptor, read_camera
from .orchard_guarded_handoff import ACTION_SOURCE, ROLES, choose, phase, record_forecast_position_checks
from .orchard_phase_gate import timely, trigger
from .orchard_phase_probe import MIN_SPACING_NS
from .orchard_same_pose_branch_evidence import shapes
from .orchard_same_pose_branch_probe import stash_fixtures
from .stem_match_plan import pose_gap


SCHEMA = "guarded-canonical-evidence-closed-loop-mobile-v1"
SEED = 2026112152


def freeze(parent, prior, cohort, out):
    template, proven = parent/"driven/protocol.json", parent/"direct/audited/verified.json"
    p,h,b,d = map(read,(template,proven,prior,cohort))
    t = p["tree"]
    if b["thresholds"]["line"] is None or not any(r["stages"]["recovered_loaded_exit"] for r in h["rows"]):
        raise ValueError("This diagnostic needs an unchanged completed route and a frozen geometric cutoff")
    tree, = [r for r in d["jobs"] if r["tree"]==t]
    old = Path(next(r["branch"] for r in p["jobs"] if r["role"]=="native"))
    sub = Path(f"tree_{t:03d}")/mobile.METHOD
    c,h0,t0 = old/"comparison.json",old/sub/"cohort.json",old/sub/"trial.json"
    compare,bank,run = map(read,(c,h0,t0))
    case, = run["trials"]
    if compare["reacquisition_mode"]!=old.name or (tree["site"],tree["park"])!=(case["site"],case["park"]):
        raise ValueError("The learned evidence study must refer to the unchanged driven park and fruit")
    files = p["inputs"]|h["inputs"]|b["inputs"]|d["inputs"]|run["inputs"]|compare["inputs"]|fingerprints(
            [Path(__file__),Path(__file__).with_name("orchard_guarded_handoff.py"),template,proven,prior,cohort,c,h0,t0])
    require_hashes(files)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    roles = sorted(ROLES,key=lambda k:digest(SEED,t,k))
    for i, profile in enumerate(("minus","plus")):
        for role in roles[::(-1 if i else 1)]:
            ident = f"{profile}_{role}"
            root = out/ident/old.name
            (root/sub).mkdir(parents=True)
            c,h0,t0 = root/"comparison.json",root/sub/"cohort.json",root/sub/"trial.json"
            save(c,compare|dict(inputs=files,guarded_profile=profile,guarded_role=role,guarded_schema=SCHEMA))
            save(h0,bank)
            save(t0,run|dict(inputs=run["inputs"]|fingerprints([c,h0])))
            jobs.append(dict(id=ident,tree=t,site=tree["site"],profile=profile,role=role,branch=str(root),
                             catalogue=tree["catalogue"],inputs=fingerprints([c,h0,t0])))
    scope = ("Previously exposed, actually driven target with two opposite controlled obstacle placements. "
             "No truth used by the selector. A separate physical depth guard may permit one noncontact open-arm "
             "stroke, while the original downstream forecast, terminal optics, native CLOSE and loaded route remain.")
    save(out/"protocol.json",dict(schema=SCHEMA,adapter=p["adapter"],park=p["park"],route=p["route_file"],
         inputs=files,model=str(prior),jobs=jobs,scope=scope))
    print(json.dumps(dict(jobs=[j["id"] for j in jobs],tree=t)),flush=True)


@contextmanager
def install(model,job):
    from . import mobile_trial, orchard_measured_repair as measured, orchard_phase_mobile_challenge as challenge
    from .orchard_factorized_schedule import installed as schedule
    from .orchard_phase_mobile_recenter import synchronized_return

    prepare,capture = mobile_trial.prepare,measured.gated_capture

    def with_fixture(source,scene,*args,**kwargs):
        manifest = prepare(source,scene,*args,**kwargs)
        if manifest["can_required_for_motion"] or manifest["hpm6750_enabled"]:
            raise RuntimeError("Never install a research fixture in a hardware mission")
        stash_fixtures(scene/"world.sdf")
        return manifest

    with schedule(mobile.SCHEDULE), synchronized_return(), record_forecast_position_checks():
        def include(base):
            camera = mobile.matched_frame(capture(base))
            return phase(challenge.challenged(camera),camera.execute,model,job)

        mobile_trial.prepare,measured.gated_capture = with_fixture,include
        try:
            yield
        finally:
            mobile_trial.prepare,measured.gated_capture = prepare,capture


def run(root,ident):
    from .orchard_wrist_reacquisition import run as drive

    p = read(root/"protocol.json")
    if (p["schema"]!=SCHEMA or (os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1")):
        raise RuntimeError("This handoff is limited to the isolated Gazebo domain")
    job, = [j for j in p["jobs"] if j["id"]==ident]
    require_hashes(p["inputs"]|job["inputs"])
    model = read(Path(p["model"]))
    with install(model,job):
        drive(Path(job["branch"]),mobile.out_path(job))


def batch(root):
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    # The native mobile driver owns the simulation lock for the whole episode.
    for j in cfg["jobs"]:
        path = mobile.out_path(j)
        end = path.with_suffix(".exit.json")
        if end.is_file():
            continue
        path.parent.mkdir(exist_ok=True)
        cmd = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--job",j["id"]]
        print(json.dumps(dict(id=j["id"],stage="start")),flush=True)
        with path.with_suffix(".log").open("x",buffering=1) as fp:
            status = subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(end,dict(argv=cmd,code=status,tree=j["tree"],mode=mobile.WRIST_MODE))
        print(json.dumps(dict(id=j["id"],exit=status)),flush=True)


def evidence(job, events, info, signed, model):
    mark = unique(events,"guarded_handoff_fixture")
    wanted = unique(events,"guarded_handoff_trigger")
    pick = unique(events,"guarded_handoff_choice")
    guard = unique(events,"guarded_handoff_evidence")
    permit = unique(events,"guarded_handoff_permit")
    stroke = unique(events,"guarded_handoff_open_stroke")
    advance = unique(events,"task_policy_step",action="ADVANCE",accepted=True,guard_state="pregrasp")
    closer = unique(events,"phase_challenge_position")
    checks = unique(events,"guarded_forecast_position_checks")
    if mark and (mark["profile"]!=job["profile"] or mark["mesh"]["vertices"]!=2*N_SIDES+2 or
                 max(pose_gap(mark["actual"],mark["planned"]["pose"]))>1e-6 or not mark["mesh"]["open_arm_valid"] or
                 closer and (closer["request_m"]!=DESIGN_ADVANCE_M or closer["sim_time"]<mark["sim_time"])):
        raise ValueError("Physical branch, registered side or matched approach was altered")
    if job["role"]=="native" and any((wanted,pick,guard,permit,stroke)) or (
            advance and bool(advance.get("action_source")==ACTION_SOURCE)!=bool(permit)):
        raise ValueError("A separate permit must not be reported as native VLA authority")

    def image(path):
        proof = unique(events,"native_optical_joint_sync",frame=path,accepted=True)
        if proof is None:
            raise ValueError(f"No original measured open-arm exposure for {path}")
        signed[path] = proof["sha256"]
        require_hashes({path:signed[path]})
        return proof

    if wanted:
        src = image(wanted["raw"])
        original = info/wanted["raw_vla"]["model_input"]
        signed |= fingerprints([original])
        if (not mark or not closer or wanted["initial_ns"]!=src["depth_stamp_ns"] or
                wanted["initial_ns"]<=closer["present_ns"] or
                wanted["reason"]!=trigger(wanted["original_action"],wanted["raw_vla"]["margin"])):
            raise ValueError("The probe did not follow the original measured phase trigger")
        if pick:
            with np.load(wanted["raw"],allow_pickle=False) as f:
                tcp = f["tcp_in_base"]
            features = action_features(read_camera(wanted["raw"]),tcp,wanted["nominal"],pick["plans"])
            label,values = choose(job["role"],model["models"]["x"],features,pick["decision_ns"]-wanted["initial_ns"],pick["wall_ns"])
            if label!=pick["label"] or values.keys()!=pick["scores"].keys() or any(abs(pick["scores"][z]-v)>1e-8 for z,v in values.items()):
                raise ValueError("The sealed view choice did not reproduce from the first camera frame")
        if guard:
            observations = [image(r["raw"]) for r in guard["records"]]
            for r in guard["records"]:
                signed |= fingerprints([r["encoded"]])
            pair = [r["depth_stamp_ns"] for r in observations]
            if (not pick or pick["label"]!=guard["label"] or len(pair)!=2 or not
                    pick["decision_ns"]<pair[0]<=pair[1]-MIN_SPACING_NS):
                raise ValueError("Evidence was not physically acquired after the selected view")
            measures = descriptor([read_camera(r["raw"]) for r in guard["records"]],wanted["nominal"])
            value = scalar(measures,"line")
            cutoff = model["thresholds"]["line"]
            if (value!=guard["geometry_score"] or cutoff!=guard["threshold"] or decision(value,cutoff)!=guard["agrees"]):
                raise ValueError("The optical threshold decision did not reproduce")
    if permit:
        src = image(permit["raw"])
        if (not guard or not guard["agrees"] or permit["contact_authority"] or
                permit["first_image_ns"]!=wanted["initial_ns"] or
                not timely(wanted["initial_ns"],permit["effective_ns"],permit["wall_ns"]) or
                not pair[-1]<src["depth_stamp_ns"]<=permit["effective_ns"]):
            raise ValueError("The noncontact permit was stale, out of order, or not physically verified")
        if advance and (advance["wrist_stamp_ns"]!=src["depth_stamp_ns"] or
                        advance["original_action"]!=wanted["original_action"] or advance["policy"]!="CanonicalDepthGuard"):
            raise ValueError("The execution does not use the independent fresh permit")
        if stroke and (not advance or stroke["command"]!=permit["midpoint"] or stroke["error_m"]>.0015 or
                       stroke["sim_time"]<advance["sim_time"]):
            raise ValueError("The handoff exceeds the one checked open movement")
    close = unique(events,"task_policy_step",action="CLOSE",accepted=True,guard_state="at_stem")
    if close and (close.get("action_source")==ACTION_SOURCE or close["policy"]!="SmolVLA" or
                  permit and not (stroke and stroke["sim_time"]<close["sim_time"])):
        raise ValueError("Contact did not use a separate original terminal decision")
    return dict(fixture=mark,initial=wanted,choice=pick,geometry=guard,permit=permit,stroke=stroke,
                approved_advance=advance,close=close,forecast_positions=checks)


def audit(root,out):
    from .orchard_clearance_pair_evidence import native_summary
    from .orchard_factorized_evidence import joined, planning, stages, timing, verify_role
    from .orchard_schedule_evidence import forecast_evidence, scheduled_evidence
    from .orchard_terminal_live_trial import audit as terminal

    p = read(root/"protocol.json")
    signed = p["inputs"]|fingerprints([root/"protocol.json"])
    require_hashes(signed)
    model = read(Path(p["model"]))
    out.mkdir(parents=True,exist_ok=False)
    result = []
    route, = read(Path(p["route"]))["rows"]
    for j in p["jobs"]:
        folder = mobile.out_path(j)
        conf = Path(j["branch"])
        signed |= fingerprints([folder.with_suffix(s) for s in (".exit.json",".log")])
        n,t = [out/f"{j['id']}_{s}.json" for s in ("native","terminal")]
        with native_summary() as raw:
            raw(conf,n)
        report = read(n)
        signed |= report["inputs"]|fingerprints([n])
        r, = report["runs"]
        if r["status"]!="tested":
            result.append(dict(job=j,run=str(folder),status=r["status"],full_task=False))
            continue
        terminal(conf,n,t)
        signed |= read(t)["inputs"]|fingerprints([t])
        mission = read(folder/"mission.json")
        if (mission["physical_can"] or mission["manifest"]["hpm6750_enabled"] or
                mission["manifest"]["pickup_stops"][0]["park"]!=p["park"]):
            raise ValueError("Hardware or driven target changed during a software-only maneuver")
        for row,leg in zip(mission["navigation"],("ingress","egress")):
            if row["reference"]!=route[leg]["selected"]["path"]:
                raise ValueError("A role drove a different mapped route")
        world = folder/"scene/world.sdf"
        shapes(world)
        signed |= fingerprints([world,folder/"mission.json",folder/"harvest.json"])
        h = read(folder/"harvest.json")
        if h["vla"]["adapter_sha256"]!=signed[p["adapter"]]:
            raise ValueError("The VLA checkpoint changed")
        trace = h["events"]
        observed = evidence(j,trace,folder,signed,model)
        f,b = forecast_evidence(trace,read(conf/"comparison.json"),signed)
        with verify_role(mobile.SCHEDULE):
            sc,acted = scheduled_evidence(trace,f,b)
        planning(trace,sc,mobile.SCHEDULE)
        clocks = joined(trace,signed)
        timing(trace,sc,clocks)
        records = stages(r,sc,clocks)
        complete = r["mobile"]["full_task"]
        if complete and (not observed["fixture"] or not observed["close"] or not acted or not records["two_exposures"] or
                         observed["permit"] and not observed["stroke"]):
            raise ValueError("Loaded departure bypassed the observed task safeguards")
        result.append(dict(job=j,run=str(folder),status=r["outcome"],full_task=complete,error=r["mobile"].get("error"),
                           stages=records,mobile=r["mobile"],handoff=observed))
    save(out/"verified.json",dict(schema=SCHEMA,inputs=signed,scope=p["scope"],rows=result))
    print(json.dumps([dict(id=r["job"]["id"],status=r["status"],full=r["full_task"],error=r.get("error"),
                      view=(r.get("handoff",{}).get("choice") or {}).get("label"),
                      permitted=bool(r.get("handoff",{}).get("permit"))) for r in result]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","checkpoint","cohort","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.checkpoint,a.cohort,a.root)
    elif a.command=="batch":
        batch(a.root)
    elif a.command=="run":
        run(a.root,a.job)
    else:
        audit(a.root,a.output)
