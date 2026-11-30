"""Record complete physical panorama demonstrations on new witnessed training trees."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import collect_side_overview_demonstrations as capture, orchard_stowed_collection as batch
from ..orchard_overview_panorama import SCOPE
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


def register(a):
    roster = read(a.survey/"protocol.json")["cases"]
    pool = read(a.data/"manifest.json")["rows"]
    allowed = {r["tree"] for r in pool if r["split"]=="train"}
    withheld = {r["tree"] for r in pool if r["split"]!="train"}
    seen = {r["tree"] for r in pool if r["scope"]==SCOPE}
    pins = fingerprints([a.survey/"protocol.json",a.data/"manifest.json",a.fixed_plugin,Path(__file__),
                         Path(capture.__file__)])
    plans,common = [],None
    for row in roster:
        site,tree = row["site"],row["tree"]
        if tree not in allowed-withheld-seen or row["split"]!="train" or site in a.exclude:
            continue
        view = a.optical/site/"vision.json"
        optical = read(view)
        if not any(v["status"]=="supported" for k,v in optical["directions"].items() if k!="stock"):
            continue
        proof = Path(row["proof"])
        root = proof.parents[2]/"protocol.json"
        original = read(root)
        chosen, = [task for task in original["tasks"] if task["key"]==proof.parent.name]
        if (chosen["reference"]!=row["reference"] or chosen["site"]!=site or chosen["tree"]!=tree
                or optical["site"]!=site or optical["tree"]!=tree or chosen["offset"]!=[0.,0.,0.]
                or not np.allclose(chosen["park"],row["park"],atol=1.e-6,rtol=0.)):
            raise ValueError("The original fully witnessed training plant and optics must match")
        if common is None:
            common = original
        if original["schema"]!=batch.SCHEMA or any(common[k]!=original[k] for k in ("source","bench","schema")):
            raise ValueError("This training collection uses one unchanged orchard and mounted arm")
        require_hashes(optical["inputs"]|read(proof)["signed"])
        pins |= fingerprints([root,proof,view])|original["inputs"]
        seen.add(tree)
        plans.append(chosen)
    if len(plans)<3:
        raise ValueError("Require at least three additional separately witnessed original training trees")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",common|dict(tasks=plans,inputs=pins,fixture=str(a.fixed_plugin),
         purpose="additional_panorama_training_trees_only",
         scope="Exact archived original parks. Four native camera streams and physical closure, detach, carry and stow."))
    print(json.dumps(dict(sites=[x["site"] for x in plans])),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("register","run","worker"))
    for key in ("root","data","survey","optical","fixed-plugin"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    p.add_argument("--exclude",action="append",default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.task=="register":
        register(a)
    elif read(a.root/"protocol.json")["purpose"]!="additional_panorama_training_trees_only":
        raise ValueError("The declared expansion is not training-only")
    elif a.task=="worker":
        with patch.object(capture.teacher,"worker",capture.teacher.feedback.worker):
            capture.worker(a.root,a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
