"""Resume a bounded local orchard capture campaign from audited prior runs."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import MAX_BATCH_WITH_UNLOAD, MIN_FREE_BYTES
from .full_orchard_dataset import audit_run, build
from .joint_stations import read, save


def pick_unattempted(queue, complete, attempted, count):
    pending = sorted((r for r in queue if r.get("preferred_park") and r["site"] not in complete|attempted),
                     key=lambda r:(not r.get("favorable_for_early_batch"),r["quality_score"],r["site"]))
    chosen, trees = [], set()
    for row in pending:
        if row["tree"] not in trees:
            chosen.append(row)
            trees.add(row["tree"])
        if len(chosen)==count:
            break
    if len(chosen)<count:
        selected = {r["site"] for r in chosen}
        chosen += [r for r in pending if r["site"] not in selected][:count-len(chosen)]
    return [r["site"] for r in sorted(chosen,key=lambda s:s["preferred_park"]["arc_m"])]


def isolated_command(module, domain, args):
    config = (f'<CycloneDDS><Domain id="{domain}"><Discovery><ParticipantIndex>auto</ParticipantIndex>'
              '<MaxAutoParticipantIndex>75</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>')
    env = dict(os.environ,ROS_DOMAIN_ID=str(domain),ROS_LOCALHOST_ONLY="1",
               RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",CYCLONEDDS_URI=config)
    env.pop("ROS_DISCOVERY_SERVER",None)
    return subprocess.run([sys.executable,"-u","-m",f"experiments.apple_vision_rl.paper.{module}",*map(str,args)],env=env)


def states(runs):
    complete,attempted = set(),set()
    for run in runs:
        receipt,safe_refused,_ = audit_run(run)
        complete.update(r["site"] for r in receipt if r["route_complete"])
        attempted.update(r["site"] for r in receipt)
        attempted.update(r["site"] for r in safe_refused)
    return complete,attempted


def run(args):
    if os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError("Use the local closed-loop software environment")
    queue,cover = read(args.queue),read(args.coverage)
    require_hashes(queue["inputs"]|cover["inputs"])
    if {r["site"] for r in queue["entries"]}!={r["site"] for r in cover["rows"]}:
        raise ValueError("Queue must preserve every original fruit identity")
    runs = list(args.prior)
    complete,attempted = states(runs)
    args.output.mkdir(parents=True,exist_ok=False)
    initial = args.output/"campaign_registration.json"
    source = [args.queue,args.coverage,args.wood,Path(__file__)]
    save(initial,dict(batch_size=args.batch_size,passes=args.passes,initial=[str(r) for r in runs],
                      excludes_complete=sorted(complete),already_attempted=sorted(attempted),
                      inputs=fingerprints(source),scope="Software Gazebo sequential capture; no automatic retry or training."))
    for i in range(1,args.passes+1):
        if shutil.disk_usage(args.output).free<MIN_FREE_BYTES:
            raise RuntimeError("Stop before exhausting the data volume")
        sites = pick_unattempted(queue["entries"],complete,attempted,args.batch_size)
        if not sites:
            break
        cycle = args.output/f"pass_{i:03d}"
        cycle.mkdir()
        plan = cycle/"plan"
        selected = [item for site in sites for item in ("--site",site)]
        result = isolated_command("full_orchard_batch_queue",99,[
            "--campaign",args.campaign,"--coverage",args.coverage,"--output",plan,
            "--count",args.batch_size,"--budget",80,*selected])
        if result.returncode or args.plan_only:
            save(cycle/"outcome.json",dict(status="planned_only" if not result.returncode else "planning_failed",
                                         sites=sites,returncode=result.returncode))
            return result.returncode
        capture = cycle/"capture"
        result = isolated_command("full_orchard_collect",94,[
            "--plan",plan/"capture_pass.json","--wood",args.wood,"--output",capture,
            "--simulation-tracking","--simulation-unloading","--simulation-review-parks"])
        if (capture/"mission.json").is_file() and (capture/"nav_truth.jsonl").is_file():
            runs.append(capture)
            build(args.coverage,runs,cycle/"ledger.json")
            new_complete,new_attempted = states([capture])
            complete |= new_complete
            attempted |= new_attempted
        save(cycle/"outcome.json",dict(status="capture_failed" if result.returncode else "capture_finished",
                                     sites=sites,returncode=result.returncode,complete=len(complete),attempted=len(attempted)))
        if result.returncode:
            return result.returncode
    summary = dict(complete=len(complete),attempted=len(attempted),
                   queue=dict(Counter(r["stow_status"] for r in queue["entries"])),
                   deferred_attempted_without_completion=sorted(attempted-complete))
    save(args.output/"campaign_receipt.json",summary|dict(runs=[str(r) for r in runs]))
    print(json.dumps(summary),flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    for key in ("campaign","queue","coverage","wood","output"):
        parser.add_argument("--"+key,type=path,required=True)
    parser.add_argument("--prior",type=path,action="append",default=[])
    parser.add_argument("--passes",type=int,default=1)
    parser.add_argument("--batch-size",type=int,default=12)
    parser.add_argument("--plan-only",action="store_true")
    args = parser.parse_args()
    if args.passes<1 or not 1<=args.batch_size<=MAX_BATCH_WITH_UNLOAD:
        parser.error("Require a finite positive pass count and bounded tray batch size")
    raise SystemExit(run(args))
