"""Replay an offline visibility contrast with native arm, VLA and cargo dynamics."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .mobile_harvest_trials import checked
from .terminal_view_plan import SCHEMA


CONDITIONS = ("alternate","original")
TREE = 207
MODE = "mechanical_q"


def freeze(previous, capture_file, labels_file, out):
    reference = checked(previous)
    capture,labels = read(capture_file),read(labels_file)
    require_hashes(capture["inputs"]|labels["inputs"])
    if (capture["schema"]!=SCHEMA or labels["inputs"].get(str(capture_file))!=file_hash(capture_file)):
        raise ValueError("Use paired labels from exactly the checked visualization poses")
    logical, = [r for r in reference["trials"] if r["tree"]==TREE]
    shots, = [r for r in capture["records"] if r["tree"]==TREE]
    optics, = [r for r in labels["records"] if r["tree"]==TREE]
    reg, = [r for r in read(previous/"cohort.json")["rows"] if r["tree"]==TREE and r["status"]=="scheduled"]
    origin = previous/"runs"/f"tree_{TREE:03d}_{MODE}"
    hist = read(origin/"harvest.json")
    if (origin.with_suffix(".exit.json").exists() and read(origin.with_suffix(".exit.json"))["code"]==0 or
            any(x["event"]=="stem_contacts_confirmed" for x in hist["events"])):
        raise ValueError("Require the original failure before any verified close")
    actual = shots["selected"]
    station = actual["station"]
    if ((shots["site"],station["park"])!=(logical["site"],logical["park"]) or
            optics["site"]!=logical["site"] or optics["split"]!="diagnostic"):
        raise ValueError("Route endpoint and fixed native target are part of this comparison")
    original, = [d for d in optics["rows"] if d["angle"]==station["baseline"] and d.get("verified") is False]
    base = Rotation.from_quat(station["base"][3:])
    a0 = actual["actions"][original["index"]]["approach_direction_in_base"]
    if not np.allclose(base.apply(a0),logical["world_direction"],atol=.001,rtol=0.):
        raise ValueError("The replay baseline does not match the original world direction")
    alternative = max((d for d in optics["rows"] if d.get("verified")),key=lambda d: (d["paired_points"],-d["index"]))
    a1 = actual["actions"][alternative["index"]]["approach_direction_in_base"]
    out.mkdir(parents=True,exist_ok=False)
    files = fingerprints([previous/"cohort.json",previous/"trial.json",origin/"harvest.json",
                        origin.with_suffix(".exit.json"),capture_file,labels_file,Path(__file__)])
    protocol = dict(schema=SCHEMA,inputs=files,tree=TREE,site=logical["site"],mode=MODE,order=CONDITIONS,
                   registration=reg,original=original|dict(direction=logical["world_direction"]),
                   alternate=alternative|dict(direction=base.apply(a1).tolist()),
                   scope="Post-diagnostic mechanically checked angle intervention on the same failed fruit. "
                        "Selected using rendered terminal labels, not a learned online policy or an independent case.")
    save(out/"protocol.json",protocol)
    for label in CONDITIONS:
        root = out/label
        root.mkdir()
        cohort = root/"cohort.json"
        save(cohort,dict(rows=[reg],scheduled=[TREE],inputs=files|fingerprints([out/"protocol.json"])))
        new = logical|dict(order=[MODE],world_direction=protocol[label]["direction"])
        save(root/"trial.json",reference|dict(inputs=reference["inputs"]|files|fingerprints([cohort]),trials=[new]))
    print(json.dumps({k:dict(angle=protocol[k]["angle"],paired_points=protocol[k]["paired_points"]) for k in CONDITIONS}),flush=True)


def run(root,label,output):
    from .orchard_transfer_trials import run as replay

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    replay(root/label,cfg["tree"],cfg["mode"],output)


def batch(root):
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Only native Gazebo in the isolated development domain may evaluate this intervention")
    for label in cfg["order"]:
        parent = root/label/"runs"
        parent.mkdir()
        out = parent/f"tree_{TREE:03d}_{MODE}"
        args = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--label",label,"--output",str(out)]
        print(json.dumps(dict(label=label,state="started")),flush=True)
        with out.with_suffix(".log").open("x",buffering=1) as log:
            code = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
        save(out.with_suffix(".exit.json"),dict(argv=args,tree=TREE,mode=MODE,label=label,code=code))
        print(json.dumps(dict(label=label,code=code)),flush=True)


def audit(root,out):
    from .heldout_results import unique
    from .live_mechanical_audit import audit_one
    from .orchard_transfer_evidence import first_failure, material_check
    from .stem_transport_fit import get_terminal
    from .stem_view_result import audit as motion_audit

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    sources = fingerprints([root/"protocol.json",Path(__file__)])
    rows=[]
    for label in cfg["order"]:
        r = root/label
        case, = checked(r)["trials"]
        center = read(Path(read(Path(case["guard"]))["centering"]))
        fit = read(Path(center["fit"]))
        require_hashes(fit["plan"])
        td = get_terminal(Path(fit["late"]))
        view = audit_one(r,TREE,MODE,case["archive"],sources)
        directory=Path(view["directory"])
        signed=material_check(directory,cfg["registration"],view["process_exit"],sources)
        result=motion_audit(directory,view["process_exit"],case["site"],td,sources)
        events=read(directory/"harvest.json")["events"] if (directory/"harvest.json").is_file() else []
        certificate=unique(events,"mobile_station_certificate_recheck")
        if certificate:
            if not np.allclose(certificate["world_direction"],cfg[label]["direction"],atol=1.e-9,rtol=0.):
                raise ValueError("The native approach differs from the frozen alternate")
        if result["full_task"] and (not certificate or not certificate["complete"] or not any(
                e["event"]=="native_optical_joint_sync" and e["accepted"] for e in events)):
            raise ValueError("Completion requires fresh physical feedback and the original guards")
        if signed:
            mission=read(directory/"mission.json")
            actual=mission.get("initial_observed_base")
            if actual and math.dist(actual[:2],cfg["registration"]["perturbed_start"][:2])>.15:
                raise ValueError("Unexpected start pose in the paired comparison")
        rows.append(dict(condition=label,registered_angle=cfg[label]["angle"],render_points=cfg[label]["paired_points"],
                         certificate=certificate,mobile=result,view=view,first_outcome=first_failure(result,view,certificate)))
        print(json.dumps(dict(label=label,stage=rows[-1]["first_outcome"],reason=result.get("error"))),flush=True)
    save(out,dict(scope=cfg["scope"],rows=rows,inputs=sources))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch","audit"))
    for key in ("root","previous","capture","labels","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    p.add_argument("--label",choices=CONDITIONS)
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.previous,a.capture,a.labels,a.root)
    elif a.action=="run":
        run(a.root,a.label,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        audit(a.root,a.output)


if __name__=="__main__":
    main()
