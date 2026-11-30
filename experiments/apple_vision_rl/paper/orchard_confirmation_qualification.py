"""Check the exact same two frozen camera/arm parks before policy comparisons."""

import argparse
import json
from pathlib import Path

from . import orchard_cross_stage_assay as assay
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "decision-independent-two-park-check-v65"
LAYOUTS = ("central_leader","open_v")
FIXED_RULE = "robust_joint"


def shortlist(path,output):
    original = read(path)
    inp = original["inputs"]|fingerprints([path,Path(__file__)])
    require_hashes(inp)
    rows = []
    for row in original["rows"]:
        two = row["selected"][FIXED_RULE]
        if len(set(two))!=len(two) or len(two)>2:
            raise ValueError("Cannot change the two fixed geometric parking nominations")
        rows.append(row|dict(parks={k:row["parks"][k] for k in two},
                             selected={key:(two if key==FIXED_RULE else []) for key in original["policies"]}))
    output.mkdir(parents=True,exist_ok=False)
    save(output/"nominations.json",original|dict(rows=rows,inputs=inp,scope=SCHEMA,
         excluded_parks=sum(len(r["parks"]) for r in original["rows"])-sum(len(r["parks"]) for r in rows)))


def freeze(proposals,output):
    p = read(proposals)
    inp = p["inputs"]|fingerprints([proposals])
    require_hashes(inp)
    out = {}
    for label in LAYOUTS:
        where, = [Path(n) for n in p["nominations"] if Path(n).parent.parent.name==label]
        here = output/label
        shortlist(where,here)
        out[label] = str(here)
        inp |= fingerprints([here/"nominations.json"])
    save(output/"protocol.json",dict(schema=SCHEMA,inputs=inp,checks=out,
         scope="Common admission only; no policy action values, contact outcomes or model fitting."))


def launch(root,label,task):
    p = read(root/"protocol.json")
    require_hashes(p["inputs"])
    if p["schema"]!=SCHEMA:
        raise ValueError("Only run the prepared blind common geometry and camera checks")
    {"capture":assay.capture,"arm":assay.arm,"report":assay.report}[task](Path(p["checks"][label]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","capture","arm","report"))
    p.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--previous",type=lambda s:Path(s).resolve())
    p.add_argument("--layout",choices=LAYOUTS)
    a = p.parse_args()
    if a.command=="freeze" and a.previous:
        freeze(a.previous,a.root)
    elif a.command!="freeze" and a.layout:
        launch(a.root,a.layout,a.command)
    else:
        p.error("Provide the original route proposals or one locked layout")
