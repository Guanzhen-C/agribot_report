"""Collect full teacher episodes on the installed orchard's active fruit."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import yaml

from . import native_orchard_phase_capture as capture, native_orchard_phase_challenge as optics
from . import native_orchard_transfer as native, native_orchard_views as views
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "original-orchard-stock-full-demonstrations-v172"
POSITIONS = (
    ("p32", .025, 0), ("p36", -.02, 0), ("p38", .025, 1), ("p41", .03, 0),
    ("p42", -.02, 1), ("p37", -.025, 1), ("p36", .045, 1), ("p38", -.045, 0),
    ("p32", .09, 0), ("p41", -.04, 1), ("p38", .06, 1), ("p37", .06, 0),
)


def freeze(survey, output):
    view, spec = survey/"verified_view_survey.json", survey/"protocol.json"
    screen, protocol = read(view),read(spec)
    if screen["schema"]!=views.SCHEMA:
        raise ValueError("Use the signed scene and native mounted camera")
    require_hashes(screen["inputs"])
    source = Path(protocol["source"])
    _,world = native.source_manifest(source)
    fruit = views.fruit_poses(world)
    samples = {r["id"]:r for r in screen["rows"] if r["state"]=="captured"}
    grid = Grid.read(source/"rdk/map.yaml")
    navigation = yaml.safe_load((source/"rdk/nav2.yaml").read_text())
    footprint = yaml.safe_load(navigation["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"])
    jobs = []
    for i,(seed,angle,k) in enumerate(POSITIONS):
        nominal = samples[seed]["park"]
        a,b = capture.FRUITS[k],capture.FRUITS[1-k]
        park = [*nominal[:2],nominal[2]+angle]
        side = (optics.projected_side(park,fruit,a,b) or
                views.paired_order(samples[seed]["conditions"][0]["support"],a,b))
        if side is None or not grid.covers_footprint(park,footprint):
            raise ValueError(f"Uncertified original nominal parking position: {seed}")
        name = f"stock_{i:02d}_{seed}_apple{a[-1]}"
        jobs.append(dict(id=name,split="train",case=dict(id=name,park=park,target=a,context=b,side=side)))
    output.mkdir(parents=True,exist_ok=False)
    save(output/"protocol.json",dict(schema=SCHEMA,source=str(source),jobs=jobs,
         inputs=screen["inputs"]|fingerprints([view,spec,Path(__file__),Path(capture.__file__)]),
         scope="Complete teacher trajectories at existing apple 5/7 sites. These repeats cannot count as "
               "unseen trees, and original apple 6 is excluded as a training target."))
    print(json.dumps(dict(registered=len(jobs),target_fruit=sorted(capture.FRUITS))),flush=True)


def record(output, limit):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("94","1"):
        raise RuntimeError("Use the native orchard's isolated software-only domain")
    protocol = output/"protocol.json"
    spec = read(protocol)
    if spec["schema"]!=SCHEMA or limit<1:
        raise ValueError("Use the published stock cohort and a positive batch size")
    require_hashes(spec["inputs"])
    with simulation_slot():
        launched = 0
        for job in spec["jobs"]:
            folder = output/"episodes"/job["id"]
            if (folder/"result.json").is_file():
                continue
            if folder.exists():
                raise RuntimeError(f"Interrupted episode must be reconciled before resuming: {folder}")
            if launched>=limit:
                break
            capture.record(Path(spec["source"]),folder,job)
            launched += 1
    summarize(output)


def summarize(output):
    protocol = output/"protocol.json"
    spec = read(protocol)
    report_path = output/"batch_status"
    report_path.mkdir(exist_ok=True)
    rows, inputs = [],spec["inputs"]|fingerprints([protocol])
    for job in spec["jobs"]:
        p = output/"episodes"/job["id"]/"result.json"
        if not p.is_file():
            rows.append(dict(job=job,status="pending"))
            continue
        r = read(p)
        if r["job"]!=job:
            raise ValueError("Sample does not match the registered orchard stop")
        require_hashes(r["inputs"])
        inputs |= r["inputs"] | fingerprints([p])
        rows.append(r)
    progress = dict(Counter(r["status"] for r in rows))
    done = len(rows)-progress.get("pending",0)
    save(report_path/f"after_{done:02d}.json",dict(schema=SCHEMA,inputs=inputs,rows=rows,counts=progress))
    print(json.dumps(dict(attempted=done,registered=len(rows),counts=progress)),flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("freeze","record"))
    a.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a.add_argument("--survey",type=lambda s:Path(s).resolve())
    a.add_argument("--limit",type=int,default=8)
    q = a.parse_args()
    freeze(q.survey,q.output) if q.mode=="freeze" else record(q.output,q.limit)
