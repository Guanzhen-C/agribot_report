"""Separate translation and attitude effects on no-contact stow admission."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .mechanical_view_graph import pose_errors


SCHEMA = "pose-only-stow-recheck-v1"


def variants(nominal, settled):
    return dict(registered=nominal,only_translation=[*settled[:3],*nominal[3:]],
                only_attitude=[*nominal[:3],*settled[3:]],actual=settled)


def transfer_residual(nominal, settled, counterfactual):
    start,actual,other = (Rotation.from_quat(p[3:]) for p in (nominal,settled,counterfactual))
    displacement = start.inv().apply(np.subtract(settled[:3],nominal[:3]))
    return [*(other.apply(displacement)+counterfactual[:3]),*(other*start.inv()*actual).as_quat()]


def recheck(oracle, forest, fruit, base):
    from .chain_oracle import state

    xyz,faces = forest.near(base)
    nearby = [f for f in fruit if max(abs(np.subtract(base[:2],f["socket_pose"][:2])))<=1.45
              and f["socket_pose"][2]<=1.7]
    oracle.start = state()
    oracle.configure(base,xyz,faces,nearby,None)
    return dict(valid=bool(oracle.start_valid),collision_pairs=oracle.start_contacts)


def run(native, roster_path, output):
    from .anchored_reach import planning_session
    from .live_mechanical_wrist import checked
    from .park_reach_search import Wood

    cfg = checked(native)
    cat_path = Path(cfg["catalogue"])
    cat = read(cat_path)
    wood = Path(cat["wood_cache"])
    forest = Wood(read(wood))
    roster = read(roster_path)
    require_hashes(roster["inputs"])
    inputs = fingerprints([Path(__file__),native/"trial.json",cat_path,wood,roster_path])
    output.mkdir(parents=True,exist_ok=False)
    setups = {r["tree"]:r["proposals"] for r in roster["trials"]}
    rows = []
    with planning_session(output,cat) as oracle:
        for trial in cfg["trials"]:
            tree = trial["tree"]
            case = trial["archive"]
            expected = case["base"]
            admissible = [(i,r) for i,r in enumerate(setups[tree]) if r["site"]==case["site"]]
            for mode in trial["order"]:
                file = native/"runs"/f"tree_{tree:03d}_{mode}"/"harvest.json"
                e = read(file)["events"]
                inputs.update(fingerprints([file]))
                cue = unique(e,"native_checked_wrist_cue")
                if cue is None:
                    continue
                actual = cue["base"]
                results = {tag:recheck(oracle,forest,cat["sites"],base) for tag,base in variants(expected,actual).items()}
                alternative = [dict(position_index=i, park=proposal["park"],
                                    nominal=recheck(oracle,forest,cat["sites"],proposal["base"]),
                                    transported=recheck(oracle,forest,cat["sites"],
                                        transfer_residual(expected,actual,proposal["base"])))
                               for i,proposal in admissible if i!=case["position_index"]]
                rows.append(dict(tree=tree,mode=mode,site=case["site"],motion_m_rad=pose_errors(expected,actual),
                                 same_stow_state=results,registered_alternatives=alternative))
                print(json.dumps(dict(tree=tree,mode=mode,results=results,
                                      alternative_passes=[r["position_index"] for r in alternative if
                                                           r["nominal"]["valid"] and r["transported"]["valid"]])),flush=True)
    save(output/"diagnosis.json",dict(schema=SCHEMA,inputs=inputs,records=rows,
         scope="Post-hoc planning-state sensitivity only, with canonical stow joints fixed. Transferred perturbations are not new physical trials."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("native","roster","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    run(a.native,a.roster,a.output)


if __name__=="__main__":
    main()
