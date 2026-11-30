"""Check end-to-end rover, wrist, VLA, bilateral contact and payload evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .live_mechanical_audit import audit_one
from .mobile_harvest_trials import checked
from .stem_transport_fit import get_terminal
from .stem_view_result import audit as audit_motion


def run(root, output):
    torch.set_num_threads(2)
    cfg = checked(root)
    files = fingerprints([Path(__file__),root/"trial.json"])
    results = []
    for row in cfg["trials"]:
        centering = Path(read(Path(row["guard"]))["centering"])
        fit_path = Path(read(centering)["fit"])
        fit = read(fit_path)
        require_hashes(fit["plan"])
        assess = get_terminal(Path(fit["late"]))
        for mode in row["order"]:
            camera = audit_one(root,row["tree"],mode,row["archive"],files)
            directory = Path(camera["directory"])
            data = audit_motion(directory,camera["process_exit"],row["site"],assess,files)
            motion = None
            if (directory/"harvest.json").is_file():
                motion = unique(read(directory/"harvest.json")["events"],"mobile_station_certificate_recheck")
            if data["full_task"] and (not camera["acquired"] or not motion or not motion["complete"]):
                raise ValueError("Passing mobile pickup must bind one target and recheck its live full-chain plan")
            results.append(dict(tree=row["tree"],site=row["site"],group=row["group"],mode=mode,
                                camera=camera,mobile=data,certificate=motion))
    tally = {}
    for group in ("first_mobile_screen","diagnostic"):
        for mode in ("shortest","mechanical_q"):
            selected = [r for r in results if (r["group"],r["mode"])==(group,mode)]
            tally[f"{group}/{mode}"] = dict(trees=len(selected),passed=sum(r["mobile"]["full_task"] for r in selected),
                     confirmed=sum(r["camera"]["acquired"] for r in selected),
                     errors=Counter(r["mobile"].get("error") or r["mobile"]["status"] for r in selected))
    save(output,dict(sources=files,station_registration=cfg["ledger"],results=results,totals=tally,
                     scope="Native local Gazebo closed-loop proof, not field/HIL or K-fold success; preserve all enrolled trees."))
    print(json.dumps(tally),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    run(a.root,a.output)


if __name__=="__main__":
    main()
