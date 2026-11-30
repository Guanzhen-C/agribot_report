"""Measure view and arm feasibility at the same parks for every frozen policy."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .orchard_cross_stage_parks import MIN_PAIR_ANGLE, POLICIES, SCHEMA


def ledger(root):
    p = root/"nominations.json"
    cfg = read(p)
    if cfg["schema"]!=SCHEMA or cfg["policies"]!=list(POLICIES):
        raise ValueError("Expected the same frozen policy comparison")
    require_hashes(cfg["inputs"])
    cat = read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    signatures = fingerprints([p,Path(__file__)])
    for row in cfg["rows"]:
        expected = set()
        for mode in POLICIES:
            ids = row["selected"][mode]
            if len(ids)>cfg["park_budget"] or len(set(ids))!=len(ids):
                raise ValueError("A method exceeded the common park-query budget")
            expected.update(ids)
        if expected!=row["parks"].keys() or any(row["site"]!=p["site"] for p in row["parks"].values()):
            raise ValueError("A method was not evaluated on its original registered fruit and parks")
    return cfg,cat,signatures


def capture(root):
    from rclpy import init, try_shutdown
    from simulate import gazebo

    from .body_capture import observe,render_scene
    from .broad_wrist_cohort import visible_prompt
    from .collect import simulation_slot
    from .mobile_harvest_search import canopy_point
    from .survey import Probe

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("The passive mounted view needs the private Gazebo ROS domain")
    cfg,cat,signed = ledger(root)
    sites={r["site"]:r for r in cat["sites"]}
    out=root/"front"
    rows={}
    with simulation_slot():
        out.mkdir(exist_ok=False)
        world=out/"world.sdf"
        render_scene(Path(cat["source"]),world,True)
        signed |= fingerprints([world])
        init()
        probe=Probe()
        try:
            with gazebo(out,out/"gazebo.log") as (proc,_):
                probe.wait_for_simulator()
                for row in cfg["rows"]:
                    tree,site = row["tree"],row["site"]
                    item=sites[site]
                    for tag,station in row["parks"].items():
                        trials = []
                        for i,base in enumerate(station["bases"]):
                            if proc.poll() is not None:
                                raise RuntimeError("Gazebo stopped taking the original parked view")
                            try:
                                obs,an = observe(probe,dict(base=base),item)
                            except TimeoutError as error:
                                trials.append(dict(profile=i,status="missing_frame",reason=str(error)))
                                continue
                            im=out/f"{tag}_{i:02d}.npz"
                            np.savez_compressed(im,**obs)
                            signed |= fingerprints([im])
                            cue=visible_prompt(obs["rgb"],obs["depth_m"],obs["camera_in_base"],obs["fov"],
                                               canopy_point(item,obs["measured_base"]))
                            trial=dict(profile=i,status="unpromptable",front_path=str(im),front_sha256=file_hash(im),
                                       base=obs["measured_base"],diagnosis=an)
                            if cue is not None:
                                trial.update(status="captured",pixel=cue[0],cue=cue[1].tolist())
                            trials.append(trial)
                        rows[tag]=dict(tree=tree,site=site,profiles=trials)
                    print(json.dumps(dict(tree=tree,parks=len(row["parks"]),counts=Counter(
                          r["status"] for tag in row["parks"] for r in rows[tag]["profiles"]))),flush=True)
        finally:
            probe.destroy_node()
            try_shutdown()
    save(out/"observed.json",dict(inputs=signed,rows=rows,scope="Real mounted probe RGB-D in paused-candidate geometry; "
          "manual-input proxy click labelled at the known fruit, measured cue lifted from depth; no contacts or motion."))


def common_actions(directions):
    return bool(len(directions)>=2 and np.any(np.asarray(directions)@np.asarray(directions).T<=math.cos(MIN_PAIR_ANGLE)))


def recheck(oracle,wood,sites,site,base,directions):
    from .anchored_reach import transport_angle
    from .chain_oracle import NoPlan,STOW,state
    from .terminal_view_plan import capture_poses

    nearby=[x for x in sites if max(abs(np.subtract(x["socket_pose"][:2],base[:2])))<=1.46
            and x["socket_pose"][2]<=1.70]
    xyz,faces=wood.near(base)
    oracle.start=state(STOW)
    oracle.configure(base,xyz,faces,nearby,None)
    if not oracle.start_valid:
        return dict(valid=[],details=[],stow_collision=oracle.start_contacts)
    oracle.configure(base,xyz,faces,nearby,site)
    valid,details=[],[]
    for i,axis in enumerate(directions):
        angle=transport_angle(axis,base,oracle.grasp,oracle.shoulder,oracle.stem)
        try:
            action,proof=capture_poses(oracle,*angle)
            if action is not None:
                valid.append(i)
            details.append(dict(index=i,angle=angle,proof=proof,action=action))
        except NoPlan as error:
            details.append(dict(index=i,angle=angle,error=str(error)))
    return dict(valid=valid,details=details)


def arm(root):
    from .anchored_reach import planning_session
    from .park_reach_search import Wood
    from .terminal_view_plan import plan_one

    cfg,cat,signed=ledger(root)
    path=Path(cat["wood_cache"])
    forest=Wood(read(path))
    signed |= fingerprints([path])
    out=root/"arm"
    out.mkdir(exist_ok=False)
    rows={}
    with planning_session(out,cat) as oracle:
        for row in cfg["rows"]:
            tree,site=row["tree"],row["site"]
            for tag,station in row["parks"].items():
                proof=plan_one(oracle,dict(tree=tree,site=site,stations=[station]),forest,cat["sites"])
                found=proof["selected"]
                live=found["actions"] if found else []
                orientation=Rotation.from_quat(station["base"][3:])
                directions=[orientation.apply(a["approach_direction_in_base"]).tolist() for a in live]
                evaluated=set(range(len(live)))
                sides=[]
                if common_actions(directions):
                    for base in station["bases"][1:]:
                        advanced=recheck(oracle,forest,cat["sites"],site,base,directions)
                        evaluated &= set(advanced["valid"])
                        sides.append(advanced)
                else:
                    evaluated.clear()
                receipt=out/f"{tag}.json"
                save(receipt,dict(whole_nominal=proof,nominal_world_directions=directions,arrival_rechecks=sides,
                     common_direction_ids=sorted(evaluated)))
                signed |= fingerprints([receipt])
                rows[tag]=dict(tree=tree,site=site,nominal_action_count=len(live),
                     nominal_pair=common_actions(directions),robust_pair=common_actions([directions[i] for i in sorted(evaluated)]),
                     proof=str(receipt))
            print(json.dumps(dict(tree=tree,parks=len(row["parks"]),pairs=[tag for tag in row["parks"] if
                 rows[tag]["nominal_pair"]],robust=[tag for tag in row["parks"] if rows[tag]["robust_pair"]])),flush=True)
    save(out/"checked.json",dict(inputs=signed,rows=rows,scope="Exact same nominal planner and direction attempts per park. "
         "Keep identical world directions over the four frozen arrival perturbations. No live contacts."))


def report(root):
    from .broad_wrist_cohort import visible_prompt
    from .mobile_harvest_search import canopy_point

    cfg,cat,signed=ledger(root)
    paths=[root/s for s in ("front/observed.json","arm/checked.json")]
    front,arms=map(read,paths)
    signed |= front["inputs"]|arms["inputs"]|fingerprints(paths)
    require_hashes(signed)
    items={x["site"]:x for x in cat["sites"]}
    summaries,selected={},[]
    for row in cfg["rows"]:
        tree,site=row["tree"],row["site"]
        for tag,station in row["parks"].items():
            f,a=front["rows"][tag],arms["rows"][tag]
            if any((q["tree"],q["site"])!=(tree,site) for q in (f,a)):
                raise ValueError("Outcome attached to the wrong physical target")
            usable, missing=[],0
            for i,(raw,base) in enumerate(zip(f["profiles"],station["bases"],strict=True)):
                if raw["profile"]!=i:
                    raise ValueError("Recorded residual order differs from the registered scenarios")
                status=raw["status"]
                if status=="missing_frame":
                    missing+=1
                    usable.append(False)
                    continue
                path=Path(raw["front_path"])
                if file_hash(path)!=raw["front_sha256"]:
                    raise ValueError("Original image changed")
                with np.load(path,allow_pickle=False) as data:
                    b=data["measured_base"]
                    if (not np.allclose(b,base,rtol=0,atol=1e-5) or not
                            0<int(data["rgb_stamp_ns"]) or abs(int(data["rgb_stamp_ns"])-int(data["depth_stamp_ns"]))>1_000_000):
                        raise ValueError("Front image did not belong to the frozen parked sample")
                    cue=visible_prompt(data["rgb"],data["depth_m"],data["camera_in_base"],float(data["fov"]),
                                       canopy_point(items[site],b))
                ok=cue is not None
                if (ok!=(status=="captured") or (ok and (list(cue[0])!=raw["pixel"] or
                        not np.allclose(cue[1],raw["cue"],rtol=0,atol=1e-8)))):
                    raise ValueError("Front visibility receipt not reproduced")
                usable.append(ok)
            original=read(Path(a["proof"]))
            act=original["whole_nominal"]["selected"]
            nominal=original["nominal_world_directions"]
            common=set(range(len(nominal)))
            if common_actions(nominal):
                for scenario in original["arrival_rechecks"]:
                    common &= set(scenario["valid"])
                if len(original["arrival_rechecks"])!=len(usable)-1:
                    raise ValueError("Not all arrival profiles checked for the viable directions")
            else:
                common.clear()
            robust=common_actions([nominal[i] for i in common])
            if (a["nominal_action_count"]!=(len(act["actions"]) if act else 0) or
                    common_actions(nominal)!=a["nominal_pair"] or robust!=a["robust_pair"] or
                    sorted(common)!=original["common_direction_ids"]):
                raise ValueError("Recorded exact arm proof does not match the summary")
            s=dict(tree=tree,site=site,park=station["park"],first_view=usable[0],all_views=all(usable),
                   usable_views=sum(usable),missing_frames=missing,nominal_actions=a["nominal_action_count"],
                   nominal_arm_pair=a["nominal_pair"],robust_arm_pair=robust,nominal_joint=usable[0] and a["nominal_pair"],
                   robust_joint=all(usable) and robust,front_frames=f["profiles"],arm_proof=a["proof"])
            summaries[tag]=s
        selected.append(dict(tree=tree,site=site,methods=row["selected"]))
    count={}
    for method in POLICIES:
        attempted=[s["methods"][method] for s in selected]
        hits=("first_view","all_views","nominal_arm_pair","robust_arm_pair","nominal_joint","robust_joint")
        count[method]=dict(candidate_checks=sum(map(len,attempted)),trees_with_parks=sum(bool(seq) for seq in attempted),
             **{m:[s["tree"] for s in selected if any(summaries[tag][m] for tag in s["methods"][method])] for m in hits})
    save(root/"verified.json",dict(inputs=signed,scope=cfg["scope"],tree_count=len(selected),per_method=count,
         records=selected,parks=summaries))
    print(json.dumps(dict(trees=len(selected),unique=len(summaries),methods={
          m:{k:len(v) if isinstance(v,list) else v for k,v in d.items()} for m,d in count.items()})),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("capture","arm","report"))
    p.add_argument("--root",type=lambda v:Path(v).resolve(),required=True)
    a=p.parse_args()
    {"capture":capture,"arm":arm,"report":report}[a.mode](a.root)
