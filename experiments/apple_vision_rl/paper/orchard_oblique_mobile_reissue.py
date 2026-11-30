"""Reissue and independently audit the unchanged single-lock mobile comparison."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from . import orchard_oblique_mobile as stage
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save


LOCK_ERROR = "RuntimeError: Another orchard research capture is running"


def reissue(previous, root):
    source = previous/"protocol.json"
    p = read(source)
    if p["schema"]!=stage.SCHEMA or p.get("launcher_only_reissue"):
        raise ValueError("Use the original double-lock startup receipts")
    signed = p["inputs"]|fingerprints([source,Path(__file__)])
    recorded = []
    for j in p["jobs"]:
        run = stage.out_path(j)
        logfile, receipt = run.with_suffix(".log"),run.with_suffix(".exit.json")
        if (run.is_dir() or not receipt.is_file() or read(receipt)["code"]==0 or
                LOCK_ERROR not in logfile.read_text()):
            raise ValueError("Reissue only startup-censored episodes with no Gazebo motion")
        recorded.append(str(receipt))
        signed |= fingerprints([logfile,receipt])|j["inputs"]
    require_hashes(signed)
    root.mkdir(exist_ok=False,parents=True)
    jobs = []
    for j in p["jobs"]:
        source = Path(j["branch"])
        branch = root/j["id"]/source.name
        cwd = branch/f"tree_{j['tree']:03d}"/stage.METHOD
        origin = source/cwd.relative_to(branch)
        cwd.mkdir(parents=True)
        c,h,t = branch/"comparison.json",cwd/"cohort.json",cwd/"trial.json"
        save(c,read(source/"comparison.json")|dict(inputs=signed))
        save(h,read(origin/"cohort.json"))
        save(t,read(origin/"trial.json")|dict(inputs=signed|fingerprints([c,h])))
        jobs.append(j|dict(branch=str(branch),inputs=fingerprints([c,h,t])))
    save(root/"protocol.json",p|dict(jobs=jobs,inputs=signed,launcher_only_reissue=True,
         previous=str(previous),startup_receipts=recorded))
    print(json.dumps(dict(registered=len(jobs),startup_censored=len(recorded))),flush=True)


def batch(root):
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=stage.SCHEMA or not cfg.get("launcher_only_reissue"):
        raise ValueError("Use the single-lock reissue")
    # mobile_trial.run owns the lock for each real world. Do not acquire it twice.
    for j in cfg["jobs"]:
        require_hashes(j["inputs"])
        out = stage.out_path(j)
        log, receipt = out.with_suffix(".log"),out.with_suffix(".exit.json")
        if receipt.is_file():
            continue
        out.parent.mkdir(exist_ok=True)
        cmd = [sys.executable,"-m",stage.__name__,"run","--root",str(root),"--job",j["id"]]
        print(json.dumps(j["id"]+" start"),flush=True)
        with log.open("x",buffering=1) as stream:
            code = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
        save(receipt,dict(argv=cmd,tree=j["tree"],mode=stage.WRIST_MODE,code=code))
        print(json.dumps(dict(id=j["id"],rc=code)),flush=True)


def audit(root, output, block=None):
    import torch

    from .orchard_clearance_pair_evidence import native_summary
    from .orchard_factorized_evidence import joined, planning, stages, timing, verify_role
    from .orchard_oblique_closed_loop import validate_motion
    from .orchard_schedule_evidence import forecast_evidence, scheduled_evidence
    from .orchard_terminal_live_trial import audit as terminal

    p = root/"protocol.json"
    cfg = read(p)
    signed = cfg["inputs"]|fingerprints([p,Path(__file__)])
    require_hashes(signed)
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=False)
    actual_routes, = read(Path(cfg["route_file"]))["rows"]
    rows = []
    for job in cfg["jobs"]:
        if block is not None and job["block"]!=block:
            continue
        require_hashes(job["inputs"])
        run, branch = stage.out_path(job),Path(job["branch"])
        end, log = run.with_suffix(".exit.json"),run.with_suffix(".log")
        if not end.is_file():
            raise ValueError("This experiment block has not terminated")
        signed |= fingerprints([end,log])
        row = {k:job[k] for k in ("tree","site","id","role","block")} | dict(run=str(run))
        code = read(end)["code"]
        if not (run/"mission.json").is_file():
            if not code:
                raise ValueError("No physical mission behind successful process")
            rows.append(row | dict(status="bootstrap_failure",code=code,stages={},
                                   error=log.read_text().splitlines()[-1]))
            continue
        n = output/(job["id"]+"_native.json")
        with native_summary() as base:
            base(branch,n)
        evidence = read(n)
        found, = evidence["runs"]
        if found["view"]["directory"]!=str(run):
            raise ValueError("Audited the wrong physical execution")
        signed |= fingerprints([n])|evidence["inputs"]
        mission = read(run/"mission.json")
        spec = mission["manifest"]
        if (mission["physical_can"] or spec["hpm6750_enabled"] or spec["paper_target_site"]!=cfg["site"] or
                spec["pickup_stops"][0]["park"]!=cfg["park"] or not spec["forward_only"]):
            raise ValueError("Runtime route, fruit, or simulation mode did not match registration")
        for received,stage_name,ref in zip(mission["navigation"],("mobile_to_pickup","mobile_with_cargo"),
                                         ("ingress","egress")):
            if received["phase"]!=stage_name or received["reference"]!=actual_routes[ref]["selected"]["path"]:
                raise ValueError("A route different from the registered turn was executed")
        if len(mission["navigation"])>2:
            raise ValueError("Additional unregistered vehicle excursion")

        h = run/"harvest.json"
        retry = schedule = performed = first = None
        clocks = []
        if h.is_file():
            doc = read(h)
            events = doc["events"]
            meta = doc["vla"]
            if meta["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]]:
                raise ValueError("The whole-task action model changed during the mobile study")
            model = read(branch/"comparison.json")
            terminal_proof = output/(job["id"]+"_terminal.json")
            terminal(branch,n,terminal_proof)
            signed |= read(terminal_proof)["inputs"] | fingerprints([h,terminal_proof])
            retry = validate_motion(events,job,meta,signed)
            first = ((retry or {}).get("initial") or next((q for q in events
                if q["event"]=="task_policy_step" and q["guard_state"]=="pregrasp"),None))
            forecast, options = forecast_evidence(events,model,signed)
            with verify_role(stage.SCHEDULE):
                schedule,performed = scheduled_evidence(events,forecast,options)
            planning(events,schedule,stage.SCHEDULE)
            clocks = joined(events,signed)
            timing(events,schedule,clocks)
            if retry and forecast:
                handoff = retry["restored"]
                if (not handoff or handoff["raw"] not in forecast["early_frames"] or
                        forecast["RGBD_stamps_ns"][0]!=handoff["wrist_ns"]):
                    raise ValueError("The scheduler used neither the original approval nor restored canonical view")
        final = found["mobile"]
        standard = stages(found,schedule,clocks)
        if (performed and performed["anchor_stamps_ns"]!=[q["image_ns"] for q in clocks if q["accepted"]] or
                final["full_task"] and (not performed or len(mission["navigation"])!=2 or
                not all(a["status"]=="succeeded" for a in mission["navigation"]))):
            raise ValueError("Reported completion bypassed the physical route or real landmark schedule")
        admitted = bool(retry and retry["restored"])
        if admitted and (not standard["park"] or not standard["target"] or job["role"]=="native"):
            raise ValueError("A recovery was authorized outside a real parked, identified mobile task")
        stages_ = standard|dict(triggered=retry is not None,restored=admitted,
                                recovered_loaded_exit=admitted and final["full_task"])
        rows.append(row|dict(code=code,status=found["outcome"],stages=stages_,error=final.get("error"),
             first=first,retry=retry,schedule=schedule,completed_schedule=performed,mobile=final,
             observed_start=spec["spawn"],evidence=str(n)))
    counts = {}
    for role in stage.ROLES:
        tested = [r for r in rows if r["role"]==role]
        counts[role] = dict(attempted=len(tested),
                            stages=Counter(k for r in tested for k,v in r["stages"].items() if v))
    save(output/"verified.json",dict(schema=stage.SCHEMA,inputs=signed,counts=counts,rows=rows,scope=cfg["scope"]))
    print(json.dumps([dict(id=r["id"],status=r["status"],stages=r["stages"],error=r.get("error")) for r in rows]),
          flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("reissue","batch","audit"))
    for k in ("root","previous","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--block",type=int,choices=(0,1))
    a = p.parse_args()
    if a.action=="reissue" and a.previous:
        reissue(a.previous,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="audit" and a.output:
        audit(a.root,a.output,a.block)
    else:
        p.error("Supply the bootstrap receipts or a sealed audit destination")
