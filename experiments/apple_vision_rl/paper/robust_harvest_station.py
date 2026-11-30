"""Screen the same fruit from prelisted alternative stations under measured pose residuals."""

import argparse
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .mechanical_park_diagnosis import recheck, transfer_residual


SCHEMA = "same-fruit-multi-pose-complete-arm-chain-preflight-v1"


def run(native, roster_file, diagnosis_file, output):
    from .anchored_reach import planning_session
    from .chain_oracle import STOW
    from .live_mechanical_wrist import checked
    from .park_reach_search import Wood, certify, screen_one

    cfg = checked(native)
    catalogue = Path(cfg["catalogue"])
    cat = read(catalogue)
    mesh = Path(cat["wood_cache"])
    wood = Wood(read(mesh))
    diagnosis = read(diagnosis_file)
    require_hashes(diagnosis["inputs"])
    roster = read(roster_file)
    require_hashes(roster["inputs"])
    indexed = {r["tree"]:r for r in roster["trials"]}
    sources = fingerprints([Path(__file__),native/"trial.json",roster_file,diagnosis_file,mesh,catalogue])
    output.mkdir(parents=True,exist_ok=False)
    rows = []
    with planning_session(output,cat) as oracle:
        for spec in cfg["trials"]:
            a = spec["archive"]
            trial, name, nominal = spec["tree"],a["site"],a["base"]
            registered = indexed[trial]["proposals"]
            offsets = []
            indices = None
            for mode in spec["order"]:
                path = native/"runs"/f"tree_{trial:03d}_{mode}"/"harvest.json"
                sources.update(fingerprints([path]))
                actual = unique(read(path)["events"],"native_checked_wrist_cue")["base"]
                offsets.append(actual)
                case, = [r for r in diagnosis["records"] if r["tree"]==trial and r["mode"]==mode]
                possible = {r["position_index"] for r in case["registered_alternatives"]
                            if r["nominal"]["valid"] and r["transported"]["valid"]}
                indices = possible if indices is None else indices & possible
            args = spec["launch"]
            model = Path(args[args.index("--chain")+1])
            sources.update(fingerprints([model]))
            with np.load(model,allow_pickle=False) as f:
                angles = f["angles"].tolist()
            assessed = []
            for i in sorted(indices):
                row = registered[i]
                if row["site"]!=name:
                    raise ValueError("Cannot silently replace the originally requested fruit")
                pose = row["base"]
                perturbed = [transfer_residual(nominal,p,pose) for p in offsets]
                near = [s for s in cat["sites"] if max(abs(np.subtract(s["socket_pose"][:2],pose[:2])))<=1.46
                        and s["socket_pose"][2]<=1.7]
                case = dict(joints=STOW,fruits=near,target=name)
                center = screen_one(oracle,pose,wood,case,angles)
                sensitivity = []
                if "passed" in center:
                    for body in perturbed:
                        # Use the same approach direction in the world, not the same shifted joint-frame angles.
                        free = recheck(oracle,wood,cat["sites"],body)
                        sensitivity.append(certify(oracle,body,wood,case,center["passed"]["world_direction"])
                                           if free["valid"] else free)
                passed = "passed" in center and all(p.get("labels")==[1]*4 for p in sensitivity)
                assessed.append(dict(index=i,park=row["park"],site=name,nominal=center,
                                     transported=sensitivity,complete_all=passed))
                print(json.dumps(dict(tree=trial,station=i,robust_full_chain_preflight=passed)),flush=True)
            winner = next((r["index"] for r in assessed if r["complete_all"]),None)
            rows.append(dict(tree=trial,site=name,registered_same_fruit_stations=len(
                  [r for r in registered if r["site"]==name]),tested=assessed,selected=winner))
    save(output/"screen.json",dict(schema=SCHEMA,inputs=sources,rows=rows,
         scope="Post-diagnostic preflight only. Collision-free stow plus the same full-chain approach preserve original fruit, "
               "without changing any registered outcomes. Two local observed residuals are not a distributional guarantee."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native","roster","diagnosis","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    run(a.native,a.roster,a.diagnosis,a.output)


if __name__=="__main__":
    main()
