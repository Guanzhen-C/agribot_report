"""Capture physical panorama labels on disjoint original trees for evaluation only."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import collect_side_overview_demonstrations as capture, orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save

PURPOSE = "held_original_evaluation_only"


def register(a):
    manifest = read(a.manifest)
    trained = {r["tree"] for r in manifest["rows"] if r["split"]=="train"}
    known = {r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    if trained&known:
        raise ValueError("A tree cannot appear in more than one learner partition")
    protocol = a.survey/"protocol.json"
    pins = fingerprints([protocol,a.manifest,a.fixed_plugin,Path(__file__),Path(capture.__file__)])
    cases,config = [],None
    for row in read(protocol)["cases"]:
        if row["tree"] in trained or row["tree"] not in known or row["split"]=="train":
            continue
        vision = a.optical/row["site"]/"vision.json"
        directions = read(vision)
        eyes = directions["directions"]
        if eyes["wide"]["status"]=="supported" or not any(eyes[k]["status"]=="supported" for k in ("left","right")):
            continue
        source = Path(row["proof"])
        root = source.parents[2]/"protocol.json"
        data = read(root)
        task, = (t for t in data["tasks"] if t["key"]==source.parent.name)
        if (directions["site"]!=row["site"] or directions["tree"]!=row["tree"] or
                task["reference"]!=row["reference"] or task["tree"]!=row["tree"] or
                data["schema"]!=batch.SCHEMA or not np.allclose(task["park"],row["park"],rtol=0.,atol=1.e-6)):
            raise ValueError("Do not replay a different physical scene as a held sample")
        require_hashes(directions["inputs"]|read(source)["signed"])
        if config is None:
            config = data
        if any(data[k]!=config[k] for k in ("source","schema","bench")):
            raise ValueError("Held manifests must have the original same actuator plant")
        pins |= data["inputs"]|fingerprints([vision,source,root])
        cases.append(task)
    if len({r["tree"] for r in cases})<3:
        raise ValueError("Need three distinct, previously withheld trees for the side-camera contrast")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",config|dict(tasks=cases,inputs=pins,fixture=str(a.fixed_plugin),purpose=PURPOSE,
         evaluated_trees=sorted({r["tree"] for r in cases}),trained_trees=sorted(trained)))
    print(json.dumps(dict(purpose=PURPOSE,sites=[r["site"] for r in cases])),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("register","run","worker"))
    for k in ("root","survey","optical","manifest","fixed-plugin"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--key")
    a = p.parse_args()
    if a.command=="register":
        register(a)
    elif read(a.root/"protocol.json")["purpose"]!=PURPOSE:
        raise ValueError("This camera cohort is not designated as evaluation-only")
    elif a.command=="worker":
        capture.worker(a.root,a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
