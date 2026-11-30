"""Freeze and acquire paired approach sequences without closing the gripper."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess

from .approach_capture import FOLDS, fingerprints, require_hashes
from .collect import EXPERIMENT, simulation_slot
from .joint_stations import read, save
from .stem_view_capture import SCHEMA as STATIC_SCHEMA


HERE = Path(__file__).resolve().parent
LAUNCHER = HERE/"run_stem_transport_trial.sh"
SCHEMA = "persistent-stem-axis-approach-v1"
MID_M = .026
PHASES = ("early","middle","terminal")


def schedule(tree):
    prng = random.Random(f"1176:{tree}")
    pair = [(-16,-4),(-8,4),(0,0),(8,-4),(16,4)]
    prng.shuffle(pair)
    return [dict(index=i,angle_deg=a,terminal_jaw_mm=d,middle_jaw_mm=float(prng.choice((-2,2))))
            for i,(a,d) in enumerate(pair)]


def freeze(root, previous):
    src = read(previous)
    if src["schema"]!=STATIC_SCHEMA:
        raise ValueError("The previous open-view tree allocation is required")
    require_hashes(src["inputs"])
    require_hashes(read(Path(src["catalogue"]))["fingerprints"])
    jobs = [job|dict(probes=schedule(job["tree"])) for job in src["jobs"]]
    local = [Path(__file__),LAUNCHER,HERE/"stem_transport_trial.py",previous]
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",dict(schema=SCHEMA,catalogue=src["catalogue"],chain=src["chain"],jobs=jobs,
         groups=src["groups"],inputs=src["inputs"]|fingerprints(local),
         scope="One attached fruit at three measured open-jaw phases per intervention. No detach or cargo."))
    print(json.dumps({f:sum(len(job["probes"]) for job in jobs if job["split"]==f) for f in FOLDS}))


def record(root, plan, split):
    attempts = root/"attempts"
    attempts.mkdir(exist_ok=True)
    with simulation_slot():
        for job in plan["jobs"]:
            if job["split"]!=split:
                continue
            out = root/job["id"]
            result = attempts/(job["id"]+".json")
            if result.exists():
                continue
            cmd = ["bash",str(LAUNCHER),"--plan",str(root/"protocol.json"),"--output",str(out),"--job",job["id"]]
            with out.with_suffix(".log").open("x") as stream:
                process = subprocess.run(cmd,cwd=EXPERIMENT.parents[1],stdout=stream,stderr=subprocess.STDOUT,
                    check=False,env=dict(os.environ,ROS_LOG_DIR=str(root/"ros_logs"),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2"))
            rows = sorted(out.glob("probe_*/path.json"))
            files = [out/"summary.json",out/"harvest.json",out/"scene/world.sdf",out.with_suffix(".log"),*rows]
            src = fingerprints(p for p in files if p.is_file())
            counts = {phase:sum(phase in read(p)["frames"] for p in rows) for phase in PHASES}
            save(result,dict(job=job,code=process.returncode,records=list(map(str,rows)),sources=src,argv=cmd,counts=counts))
            print(json.dumps(dict(job=job["id"],code=process.returncode,counts=counts)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","record"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--previous",type=Path)
    p.add_argument("--split",choices=FOLDS)
    args = p.parse_args()
    root = args.output.resolve()
    if args.mode=="freeze" and args.previous:
        freeze(root,args.previous.resolve())
    elif args.mode=="record" and args.split:
        protocol = read(root/"protocol.json")
        require_hashes(protocol["inputs"])
        if protocol["schema"]!=SCHEMA:
            raise ValueError("Wrong temporal protocol")
        record(root,protocol,args.split)
    else:
        p.error("Use --previous to freeze and --split to record")


if __name__=="__main__":
    main()
