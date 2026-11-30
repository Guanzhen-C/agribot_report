"""Prospectively test frozen models at original parks with different headings."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from task_vla_wire import Action, OVERVIEW_FOV, OVERVIEW_POSE, SCHEMA as STATE_SCHEMA
from . import native_orchard_phase_capture as capture, native_orchard_phase_fit as fit
from . import native_orchard_transfer as native, native_orchard_views as views
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "original-orchard-unseen-heading-challenge-v165"
HEADINGS = (
    ("p32",.18,0),("p32",-.15,1),("p33",.14,1),
    ("p36",-.13,0),("p38",.16,0),("p42",.18,1),
)


def projected_side(park, fruit_poses, chosen, other):
    basis = Rotation.from_euler("z",park[2]).inv()
    camera = Rotation.from_euler("xyz",OVERVIEW_POSE[3:]).inv()
    focal = 320/math.tan(OVERVIEW_FOV/2.)
    estimates = []
    for name in (chosen,other):
        center = np.subtract(fruit_poses[name]["socket"],[0.,0.,views.RADIUS_M])
        x,y,z = camera.apply(basis.apply(center-[*park[:2],.04])-OVERVIEW_POSE[:3])
        if x<=.05:
            return None
        u,v = 320.-focal*y/x,240.-focal*z/x
        if not 12<=u<=628 or not 12<=v<=468:
            return None
        estimates.append(u)
    a,b = estimates
    return ("left" if a<b else "right") if abs(a-b)>=views.MIN_GAP_PX else None


def freeze(survey, training, out):
    path = survey/"verified_view_survey.json"
    proof,spec = read(path),read(survey/"protocol.json")
    roster = training/"verified_phase_fit.json"
    fixed = read(roster)
    cfg = fit.plan(training)
    if proof["schema"]!=views.SCHEMA or fixed["schema"]!=fit.SCHEMA:
        raise ValueError("Use the installed orchard and the same training checkpoints without fine-tuning")
    require_hashes(proof["inputs"] | fixed["inputs"])
    source = Path(spec["source"])
    _,w = native.source_manifest(source)
    poses = views.fruit_poses(w)
    measured = {r["id"]:r for r in proof["rows"] if r["state"]=="captured"}
    grid = Grid.read(source/"rdk/map.yaml")
    params = yaml.safe_load((source/"rdk/nav2.yaml").read_text())
    footprint = yaml.safe_load(params["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"])
    jobs = []
    for i,(id_, angle,k) in enumerate(HEADINGS):
        nominal = measured[id_]["park"]
        park = nominal[:2]+[nominal[2]+angle]
        a,b = capture.FRUITS[k],capture.FRUITS[1-k]
        side = projected_side(park,poses,a,b)
        if not grid.covers_footprint(park,footprint):
            raise ValueError(f"Registered challenge {i} misses the original map")
        projected = side is not None
        if not projected:
            side = views.paired_order(measured[id_]["conditions"][0]["support"],a,b)
            if side is None:
                raise ValueError("No registered original camera instruction for this fruit")
        tag = f"heading_{i:02d}_{id_}_apple{a[-1]}"
        jobs.append(dict(id=tag,split="heading_challenge",case=dict(id=tag,park=park,target=a,context=b,side=side),
                         nominal=nominal,heading_delta_rad=angle,nominal_projection_admitted=projected))
    lock = fixed["inputs"] | proof["inputs"] | fingerprints([path,survey/"protocol.json",roster,Path(__file__)])
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(schema=capture.SCHEMA,study=SCHEMA,source=str(source),adapter=cfg["init"],
         fit=str(training),inputs=lock,jobs=jobs,scope="Original orchard with newly registered heading perturbations. "
         "No pose was selected from model action scores or fruit-6 replay, and each retains real collision and contact checks."))
    print(json.dumps(dict(registered=len(jobs),original_fruit=sorted(capture.FRUITS))),flush=True)


def verify_case(row):
    if row["status"] != "verified":
        return False
    a,b = row["measurements"]
    capture.verify_stroke(a,b)
    desired = row["job"]["case"]["park"][2]
    yaw = Rotation.from_quat(a["base"][3:]).as_euler("xyz")[2]
    return abs(math.remainder(yaw-desired,math.tau))<=.06


def compare(root, device):
    import torch
    from task_vla_policy import model_for, read_episode
    from vla_policy import MIN_MARGIN, verdict

    protocol, archive = root/"protocol.json", root/"verified_pair_bank.json"
    cfg, bank = read(protocol),read(archive)
    if cfg.get("study")!=SCHEMA or [r["job"] for r in bank["cases"]]!=cfg["jobs"]:
        raise ValueError("Every prospective challenge, including missing or unparkable ones, must be reported")
    require_hashes(bank["inputs"])
    prior = Path(cfg["fit"])/"verified_phase_fit.json"
    references = read(prior)
    require_hashes(references["inputs"])
    torch.set_num_threads(2)
    model = model_for(device,STATE_SCHEMA)
    data = [(row,read_episode(Path(row["data"]),STATE_SCHEMA) if verify_case(row) else None) for row in bank["cases"]]
    metrics, all_rows = {},{}
    for role,adapter in references["variants"].items():
        model.restore(Path(adapter))
        files = []
        for row,v in data:
            scores = []
            if v is not None:
                images,states,actions,commands = v
                for start in range(0,len(actions),4):
                    end = start+4
                    for k,(vector,action) in enumerate(zip(model.scores(images[start:end],states[start:end],commands[start:end]),
                                                      actions[start:end],strict=True),start=start):
                        predicted,margin = verdict(vector,len(Action))
                        scores.append(dict(step=k,wanted=Action(int(action)).name,predicted=Action(predicted).name,margin=margin,
                                           pass_=margin>=MIN_MARGIN and int(action)==predicted,
                                           advance_minus_close=float(vector[Action.ADVANCE]-vector[Action.CLOSE])))
            pair = [e for e in scores if e["wanted"] in ("ADVANCE","CLOSE")]
            files.append(dict(job=row["job"],physical_status=row["status"],error=row["error"],actions=scores,
                              pair_pass=len(pair)==2 and all(e["pass_"] for e in pair),
                              episode_pass=bool(scores) and all(e["pass_"] for e in scores)))
        n = dict(assigned=len(files),scoreable=sum(bool(r["actions"]) for r in files),
                 pair_pass=sum(r["pair_pass"] for r in files),episode_pass=sum(r["episode_pass"] for r in files))
        metrics[role],all_rows[role] = n,files
        print(json.dumps(dict(role=role,**n)),flush=True)
    ref = metrics["frozen"]
    admitted = [role for role in fit.MODES if metrics[role]["scoreable"]>=4 and
                metrics[role]["pair_pass"]>ref["pair_pass"] and metrics[role]["episode_pass"]>=ref["episode_pass"] and
                references["summary"][role]["legacy_correct"]>=references["summary"]["frozen"]["legacy_correct"]]
    best = max(admitted,key=lambda role:(metrics[role]["pair_pass"],metrics[role]["episode_pass"],role==fit.MODES[0]),
               default=None)
    save(root/"verified_heading_challenge.json",dict(schema=SCHEMA,fit=cfg["fit"],selected=best,metrics=metrics,rows=all_rows,
         inputs=bank["inputs"] | references["inputs"] | fingerprints([protocol,archive,prior,Path(__file__)]),
         scope="Prospectively registered different headings on two known original fruits, evaluated without updating "
               "the phase checkpoints. No data or outcomes of fruit 6 determine selection."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","compare"))
    for k in ("root","survey","training"):
        parser.add_argument("--"+k,type=lambda s: Path(s).resolve(),required=k=="root")
    parser.add_argument("--device",default="cuda")
    a = parser.parse_args()
    freeze(a.survey,a.training,a.root) if a.mode=="freeze" else compare(a.root,a.device)
