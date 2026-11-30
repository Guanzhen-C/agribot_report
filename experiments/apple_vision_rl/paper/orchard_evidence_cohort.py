"""Lock tree-disjoint collection of canonical branch-view evidence."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_branch_view_design import DESIGN_ADVANCE_M, MENU, SCHEMA as DESIGN
from .orchard_same_pose_branch_probe import PROFILES, SCHEMA as PROBE
from .orchard_same_pose_branch_evidence import VERIFIED


SCHEMA = "canonical-evidence-tree-disjoint-cohort-v1"
SEED = 2026112151
PARTITIONS = ("train","calibration","test")


def split(roster):
    chosen = {}
    layouts = sorted({r["layout"] for r in roster})
    if len(layouts)!=2 or len({r["tree"] for r in roster})!=len(roster):
        raise ValueError("Expected two distinct canopy families and one registered park per tree")
    for layout in layouts:
        one = [r for r in roster if r["layout"]==layout]
        if len(one)<4:
            raise ValueError("Too few trees for two locked tests and separate calibration")
        one.sort(key=lambda r:digest(SEED,"cohort",r["tree"]))
        for i,r in enumerate(one):
            chosen[r["tree"]] = ("test" if i<2 else "calibration" if i==2 else "train")
    return chosen


def freeze(geometry, prototype, optical, out):
    design,parent,actual = map(read,(geometry,prototype,optical))
    if (design["schema"],parent["schema"],actual["schema"])!=(DESIGN,PROBE,VERIFIED) or actual["source"]!=str(prototype):
        raise ValueError("Register against the original measured geometry and audited pilot cohort")
    signed = (design["inputs"]|parent["inputs"]|actual["inputs"]|
              fingerprints([geometry,prototype,optical,Path(__file__)]))
    require_hashes(signed)
    development = sorted(j["tree"] for j in parent["jobs"])
    eligible = [r["job"] for r in design["rows"] if r["status"]=="paired" and
                r["job"]["tree"] not in development]
    assignments = split(eligible)
    groups = {k:sorted(t for t,f in assignments.items() if f==k) for k in PARTITIONS}
    groups["train"] = sorted([*development,*groups["train"]])
    jobs = []
    for job in eligible:
        tree = job["tree"]
        options = sorted(MENU,key=lambda a:digest(SEED,"views",tree,a))
        profiles = sorted(PROFILES,key=lambda a:digest(SEED,"condition",tree,a))
        contexts = [dict(index=i,profile=s,advance_m=DESIGN_ADVANCE_M,order=options) for i,s in enumerate(profiles)]
        jobs.append(job|dict(contexts=contexts,fold=assignments[tree]))
    # Interleave evaluation and development launches; nothing in outcomes can affect the split.
    jobs.sort(key=lambda r:digest(SEED,"launch",r["tree"]))
    out.mkdir(parents=True,exist_ok=False)
    var = out/"capture"
    var.mkdir()
    proto = var/"protocol.json"
    save(proto,parent|dict(inputs=signed,jobs=jobs,tree_ids=[j["tree"] for j in jobs],offsets_m=[DESIGN_ADVANCE_M],
         scope="New tree-disjoint optical study; previously planned parks, one newly measured stage per tree. "
               "No training/reference views from test or calibration are used for fitting. "
               "Observation-only sandbox, no base drive or grasp success claim."))
    save(out/"split.json",dict(schema=SCHEMA,seed=SEED,partitions=groups,acquire=str(proto),prior=str(optical),
         development=development,inputs=signed|fingerprints([proto]),
         scope="Disjoint for the new readout's training, not unseen by every earlier arm or VLA study."))
    print(json.dumps(dict(partitions=groups,acquisition=[j["tree"] for j in jobs]),sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("geometry","prototype","optical","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    freeze(a.geometry,a.prototype,a.optical,a.output)
