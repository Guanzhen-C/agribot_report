"""Register a tree-disjoint bank of checked approach actions before recording optics."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import digest, read, save


SCHEMA = "pre-action-terminal-observability-v1"
SEED = 2026112132
ANGLES = ((0.,-.2),(.3,-.2),(-.3,-.2),(.6,-.2),(-.6,-.2),(.95,-.2),(-.95,-.2),
          (0.,-.4),(.6,-.38),(-.6,-.38),(.35,-.07),(-.35,-.07))
OFFSETS = ((.18,0.),(-.18,0.),(0.,-.16),(0.,.14),(.35,.05),(-.35,.05))
QUOTAS = {"train":24,"calibration":8,"test":18}
STATIONS_PER_TREE = 3
MAX_ACTIONS = 6


def nominations(v20,v25,v30,v31):
    """Preserve the exact fruit and native park of legacy successful chain certificates."""
    pool = defaultdict(list)
    for r in v20["records"]:
        if "passed" in r["plan"]:
            pool[r["tree"]].append(dict(site=r["site"],base=r["base"],park=r["park"],
                baseline=r["plan"]["passed"]["angle"],source="V20 parked development"))
    for doc,screen,source in ((v25[0],v25[1],"V25 mobile development"),
                              (v30[0],v30[1],"V30 mobile development"),
                              (v31[0],v31[1],"V31 diagnosed mobile")):
        by_tree = {r["tree"]:r for r in doc["records"]}
        for row in screen["records"]:
            for q in row["checks"]:
                if not q["passed"]:
                    continue
                raw = by_tree[row["tree"]]["proposals"][q["index"]]
                prior = q.get("grasp",q.get("plan"))["passed"]
                pool[row["tree"]].append(dict(site=raw["site"],base=raw["bases"][0],park=raw["park"],
                          baseline=prior["angle"],source=source))
    return pool


def register(broad, known, excluded):
    enrolled = []
    for tree, choices in sorted(known.items()):
        ordered = sorted(choices,key=lambda r:(r["source"]!="V31 diagnosed mobile", r["baseline"]==[0,0],r["park"]))
        first = ordered[0]
        same = [x for x in ordered if x["site"]==first["site"]]
        enrolled.append(dict(tree=tree,site=first["site"],split="diagnostic",stations=same[:STATIONS_PER_TREE]))
    candidates = [r for r in broad["trials"] if r["proposals"] and r["tree"] not in excluded|set(known)]
    choices = {"train":[r for r in candidates if r["audit_group"]=="fit" and r["split"]=="train"],
               "calibration":[r for r in candidates if r["audit_group"]=="fit" and r["split"]!="train"],
               "test":[r for r in candidates if r["audit_group"] in ("strict","secondary")]}
    for split in QUOTAS:
        todo = sorted(choices[split],key=lambda r:(split=="test" and r["audit_group"]!="strict",
                                        digest(SEED,split,r["tree"])))[:QUOTAS[split]]
        for row in todo:
            site = row["proposals"][0]["site"]
            stations = [dict(site=site,base=j["base"],park=j["park"],baseline=None,
                         source="V28 candidate, no full harvest assay")
                        for j in row["proposals"] if j["site"]==site][:STATIONS_PER_TREE]
            enrolled.append(dict(tree=row["tree"],site=site,split=split,earlier_group=row["audit_group"],stations=stations))
    if len({r["tree"] for r in enrolled})!=len(enrolled) or not all(choices.values()):
        raise ValueError("Tree identities must stay disjoint across prospective folds")
    return enrolled


def freeze(catalogue, broad, v20, v25, v30, v31, output):
    book = read(catalogue)
    roster = read(broad)
    history = [read(v31/"registration.json"),read(v25/"roster.json"),read(v30/"roster.json")]
    train_use = set().union(*(set(roster["exposure"][f]) for f in ("stem","local_vla","arm_ranker","prior_pair_and_mobile")))
    tested = {r["tree"] for r in history[0]["targets"]+history[1]["trials"]+history[2]["trials"]}
    files = [broad,catalogue,v20/"plan.json",v20/"results.json",v25/"roster.json",v25/"geometry.json",v25/"arm_screen.json",
             v30/"roster.json",v30/"geometry.json",v30/"screen.json",v31/"registration.json",
             v31/"screening/geometry.json",v31/"screening/screen.json",Path(__file__)]
    require_hashes(book["fingerprints"] | roster["inputs"])
    if roster["catalogue"]!=str(catalogue):
        raise ValueError("The action bank must be sourced from the same orchard")
    groups = [(read(v25/"geometry.json"),read(v25/"arm_screen.json")),
              (read(v30/"geometry.json"),read(v30/"screen.json")),
              (read(v31/"screening/geometry.json"),read(v31/"screening/screen.json"))]
    known = nominations(read(v20/"results.json"),*groups)
    rows = register(roster,known,train_use|tested)
    output.mkdir(parents=True,exist_ok=False)
    save(output/"protocol.json",dict(schema=SCHEMA,inputs=fingerprints(files),seed=SEED,
         catalogue=str(catalogue),rows=rows,excluded=sorted(train_use|tested),
         scope="Independent per-tree splits for this endpoint forecast; vision/kinematic exposure from V28 is not unseen data. "
               "Legacy diagnostic targets cannot enter fit/calibration/test, and native fruits are never substituted."))
    print(dict(Counter(r["split"] for r in rows)),flush=True)


def angle_sequence(prior):
    offset = [] if prior is None else [prior,*(np.add(prior,d).tolist() for d in OFFSETS)]
    seq = [tuple(round(float(v),5) for v in p) for p in (*offset,*ANGLES)]
    return list(dict.fromkeys(seq))


def capture_poses(oracle, az, el):
    from .chain_oracle import GRIPPER, finish_state

    proof = oracle.check(az,el)
    if proof["labels"]!=[1]*4:
        return None,proof
    traj,point,axis,quat = oracle.last_staging
    staged = finish_state(traj,oracle.start)
    midway = oracle.cartesian(staged,point+.034*axis,quat)
    end = oracle.cartesian(midway,oracle.grasp,quat)
    if oracle.check_current_grasp(end)["labels"]!=[1]*4:
        return None,proof|dict(recheck="loaded split approach endpoints did not certify")
    poses = {}
    for key, j in (("early",staged),("middle",midway),("terminal",end)):
        tcp,a = oracle.fk(j)
        shell,b = oracle.fk(j,GRIPPER)
        poses[key] = dict(tcp=[*tcp,*a.as_quat()],shell=[*shell,*b.as_quat()],joints=list(j.joint_state.position))
    stamp = traj.points[-1].time_from_start
    return dict(angle=[az,el],plan=proof,poses=poses,
                approach_duration_s=stamp.sec+stamp.nanosec*1e-9,approach_direction_in_base=Rotation.from_quat(
                    poses["terminal"]["tcp"][3:]).apply([0.,0.,1.]).tolist()),proof


def plan_one(oracle, row, wood, items):
    from .chain_oracle import NoPlan, STOW, frame_at_grasp, state

    checked = []
    best = None
    for idx, station in enumerate(row["stations"]):
        base = station["base"]
        near = [s for s in items if (max(abs(np.subtract(s["socket_pose"][:2],base[:2])))<=1.46
                                    and s["socket_pose"][2]<=1.70)]
        ground, faces = wood.near(base)
        oracle.start = state(STOW)
        oracle.configure(base,ground,faces,near,None)
        attempts, valid = [], []
        if not oracle.start_valid:
            checked.append(dict(index=idx,stow_collision=oracle.start_contacts))
            continue
        oracle.configure(base,ground,faces,near,row["site"])
        for az,el in angle_sequence(station["baseline"]):
            try:
                _,q = frame_at_grasp(oracle.grasp,oracle.shoulder,oracle.stem,az,el)
                timeout = oracle.ik_sec
                try:
                    oracle.ik_sec = .072
                    oracle.ik(oracle.grasp,q,oracle.start)
                finally:
                    oracle.ik_sec = timeout
                action,proof = capture_poses(oracle,az,el)
                if action is not None:
                    valid.append(action|dict(index=len(valid)))
                attempts.append(dict(angle=[az,el],checked=action is not None,proof=proof))
            except NoPlan as error:
                attempts.append(dict(angle=[az,el],checked=False,error=str(error)))
            if len(valid)==MAX_ACTIONS:
                break
        checked.append(dict(index=idx,attempts=attempts,actions=valid))
        result = dict(station=station,station_index=idx,actions=valid)
        if valid and (best is None or len(valid)>len(best["actions"])):
            best = result
        if len(valid)>=3:
            break
    return row|dict(checked=checked,selected=best)


def screen(root, only):
    from .anchored_reach import planning_session
    from .park_reach_search import Wood

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    cat = read(Path(cfg["catalogue"]))
    mesh = Path(cat["wood_cache"])
    wood = Wood(read(mesh))
    areas = root/"screen"
    areas.mkdir(exist_ok=True)
    rows = []
    with planning_session(areas,cat) as oracle:
        for row in cfg["rows"]:
            if only is not None and row["tree"] not in only:
                continue
            dst = areas/f"{row['tree']:03d}.json"
            if dst.is_file():
                result = read(dst)
                if any(result[k]!=v for k,v in row.items()):
                    raise ValueError("Cannot reuse a screen under revised registration")
            else:
                result = plan_one(oracle,row,wood,cat["sites"])
                save(dst,result)
            rows.append(result)
            print(json.dumps(dict(tree=row["tree"],split=row["split"],actions=len((result["selected"] or {}).get("actions",[])))),flush=True)
    output = root/("mechanics.json" if only is None else "mechanics_pilot.json")
    save(output,dict(schema=SCHEMA,scope="Full approach and hypothesized payload trajectory checked at a fixed nominal park; "
         "no commanded arm motion or claim of physical contact.", records=rows,
         inputs=fingerprints([root/"protocol.json",mesh,Path(__file__),*[
             areas/f"{r['tree']:03d}.json" for r in rows]])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","screen"))
    for key in ("catalogue","broad","v20","v25","v30","v31","root"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    p.add_argument("--only",type=int,nargs="+")
    args=p.parse_args()
    if args.action=="freeze":
        freeze(args.catalogue,args.broad,args.v20,args.v25,args.v30,args.v31,args.root)
    else:
        screen(args.root,args.only)


if __name__=="__main__":
    main()
