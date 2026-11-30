"""Prespecify and run open-jaw RGB-D geometry observations per orchard tree."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess

from .approach_capture import FOLDS, fingerprints, require_hashes
from .collect import EXPERIMENT, simulation_slot
from .joint_stations import read, save
from .stem_match_plan import SCHEMA as CONTACT_SCHEMA


SCHEMA = "stem-view-interventions-v1"
HERE = Path(__file__).resolve().parent
WRAPPER = HERE/"run_stem_view_trial.sh"
MATERIALS = {
    "train": ((.22,.22,.15),(.14,.15,.07),(.20,.16,.10),(.27,.22,.14)),
    "calibration": ((.17,.19,.12),(.26,.20,.12)),
    "test": ((.20,.22,.21),(.31,.23,.18),(.16,.16,.10)),
}
AMBIENT = {"train": (.68,.83,.72,.95), "calibration": (.76,.91), "test": (.64,.86,.73)}


def probes(seed, tree):
    rng = random.Random(f"{seed}-{tree}")
    middle = [-17,-9,9,17]
    rng.shuffle(middle)
    pairs = []
    for angle in (0,*middle):
        lateral = [0] if abs(angle)>10 else [-3,0,3]
        rng.shuffle(lateral)
        pairs.extend((angle,mm) for mm in lateral)
    return [dict(index=i,angle_deg=angle,jaw_mm=mm) for i,(angle,mm) in enumerate(pairs)]


def freeze(output, contact):
    prior = read(contact)
    if prior["schema"]!=CONTACT_SCHEMA:
        raise ValueError("Need the prior registered tree assignments")
    require_hashes(prior["inputs"])
    catalogue = read(Path(prior["catalogue"]))
    require_hashes(catalogue["fingerprints"])
    inputs = (contact,Path(__file__),WRAPPER,HERE/"stem_view_trial.py")
    jobs = []
    for fold in FOLDS:
        trees = [job for job in prior["jobs"] if job["split"]==fold]
        for i,job in enumerate(trees):
            jobs.append(dict(id=job["id"],site=job["site"],tree=job["tree"],park=job["park"],split=fold,
                             diffuse=MATERIALS[fold][i],ambient=AMBIENT[fold][i],probes=probes(2418,job["tree"])))
    output.mkdir(parents=True,exist_ok=False)
    save(output/"protocol.json",dict(schema=SCHEMA,inputs=prior["inputs"]|fingerprints(inputs),
              groups=prior["groups"],catalogue=prior["catalogue"],chain=prior["chain"],jobs=jobs,
              scope="One private scene per station, open jaw only, model states reserved for supervision/audit."))
    print(json.dumps({fold:sum(len(j["probes"]) for j in jobs if j["split"]==fold) for fold in FOLDS}),flush=True)


def record(root, plan, split):
    attempts = root/"attempts"
    attempts.mkdir(exist_ok=True)
    with simulation_slot():
        for job in plan["jobs"]:
            if job["split"]!=split:
                continue
            out = root/job["id"]
            entry = attempts/f"{job['id']}.json"
            if entry.exists():
                continue
            cmd = ["bash",str(WRAPPER),"--plan",str(root/"protocol.json"),"--output",str(out),"--job",job["id"]]
            with out.with_suffix(".log").open("x") as log:
                process = subprocess.run(cmd,cwd=EXPERIMENT.parents[1],stdout=log,stderr=subprocess.STDOUT,check=False,
                    env=dict(os.environ,ROS_LOG_DIR=str(root/"ros_logs"),OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2"))
            rows = sorted(out.glob("probe_*/record.json"))
            files = [out/"summary.json",out/"harvest.json",out/"scene/world.sdf",out.with_suffix(".log"),*rows]
            save(entry,dict(job=job,code=process.returncode,sources=fingerprints(p for p in files if p.is_file()),
                            records=list(map(str,rows)),cmd=cmd))
            print(json.dumps(dict(job=job["id"],code=process.returncode,saved=len(rows),
                            usable=sum(read(p)["status"]=="observed" for p in rows))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","record"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--contact",type=Path)
    p.add_argument("--split",choices=FOLDS)
    args = p.parse_args()
    root = args.output.resolve()
    if args.action=="freeze" and args.contact is not None:
        freeze(root,args.contact.resolve())
    elif args.action=="record" and args.split is not None:
        plan = read(root/"protocol.json")
        require_hashes(plan["inputs"])
        record(root,plan,args.split)
    else:
        p.error("Provide --contact for freeze or --split for record")


if __name__=="__main__":
    main()
