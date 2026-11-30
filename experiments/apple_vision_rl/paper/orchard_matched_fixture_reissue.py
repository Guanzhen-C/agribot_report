"""Reissue the registered trial with the actual MoveIt object and shape pose composed."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import orchard_matched_fixture_capture as capture
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save
from .orchard_fixture_feasibility import FIXTURE_ID, SIDES, collision_fixture
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


REVISION = "checked-composed-shape-pose-and-idempotent-stash-v74"


def install(arm, placement, base):
    from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents, PlanningSceneWorld
    from moveit_msgs.srv import GetPlanningScene
    from .chain_oracle import pose_parts
    from .orchard_same_pose_branch_probe import position_fixture

    req = GetPlanningScene.Request(components=PlanningSceneComponents(
                                   components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY))

    def observed():
        return [p for p in arm.call("/get_planning_scene",GetPlanningScene,req).scene.world.collision_objects
                if p.id==FIXTURE_ID]

    if placement is None:
        position_fixture(arm,FIXTURE_ID,capture.STASH)
        if observed():
            part = CollisionObject(id=FIXTURE_ID,operation=CollisionObject.REMOVE)
            arm.apply_scene(PlanningScene(world=PlanningSceneWorld(collision_objects=[part])))
        if observed():
            raise RuntimeError("The prior fixture remains in the checked world")
        return None

    part = collision_fixture(placement,base)
    arm.apply_scene(PlanningScene(world=PlanningSceneWorld(collision_objects=[part])))
    hits = observed()
    if len(hits)!=1:
        raise RuntimeError("Cannot read the registered MoveIt fixture")
    actual, = hits
    if (actual.header.frame_id!="base_link" or len(actual.primitives)!=1 or len(actual.primitive_poses)!=1 or
            not np.allclose(actual.primitives[0].dimensions,part.primitives[0].dimensions,atol=1e-9,rtol=0)):
        raise RuntimeError("The observed collider is not the registered cylinder")
    body,body_q = pose_parts(actual.pose)
    shape,shape_q = pose_parts(actual.primitive_poses[0])
    full = compose([*body,*body_q.as_quat()],[*shape,*shape_q.as_quat()])
    if max(pose_gap(full,capture.in_base(placement["pose"],base)))>1e-7:
        raise RuntimeError("The two collision representations have different fixture poses")
    capture.checked_start(arm)
    return position_fixture(arm,FIXTURE_ID,placement["pose"])


def freeze(qualified,prior,optics,failed,root):
    old = read(failed/"protocol.json")
    require_hashes(old["inputs"])
    files = [failed/"protocol.json"]
    for data in old["jobs"]:
        if data["qualification"]=="qualified":
            prefix = failed/data["job"]["id"]
            receipt = prefix.with_suffix(".json")
            result = read(receipt)
            require_hashes(result["inputs"])
            if not result["process_exit"] or list(prefix.glob("*/*/*.npz")):
                raise ValueError("The reissue is only for the original setup failure before view motion")
            files.append(receipt)
    if old["schema"]!=capture.SCHEMA or old["optics"]!=str(optics) or any(
            str(p) not in old["inputs"] for p in (qualified,prior/"protocol.json",optics)):
        raise ValueError("Reissue must keep the original fixture and capture registration")
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",old|dict(revision=REVISION,
         inputs=old["inputs"]|fingerprints([Path(__file__),*files])))


def worker(root,tree,out):
    old = capture.install
    capture.install = install
    try:
        capture.worker(root,tree,out)
    finally:
        capture.install = old


def record(root,limit):
    capture.isolated()
    cfg = read(root/"protocol.json")
    if cfg.get("revision")!=REVISION:
        raise ValueError("Must use a signed post-diagnostic reissue")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        items = [d for d in cfg["jobs"] if d["qualification"]=="qualified" and
                 not (root/(d["job"]["id"]+".json")).exists()]
        for data in items[:limit]:
            job = data["job"]
            out = root/job["id"]
            args = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--tree",str(job["tree"]),
                    "--output",str(out)]
            with out.with_suffix(".log").open("x") as log:
                proc = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False,
                                      env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            files = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl",".npz",".sdf")]
            save(out.with_suffix(".json"),dict(job=job,process_exit=proc.returncode,inputs=fingerprints(files)))
            print(json.dumps(dict(tree=job["tree"],exit=proc.returncode)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker"))
    for name in ("root","qualified","prior","optics","output","failed"):
        parser.add_argument("--"+name,required=name=="root",type=lambda s:Path(s).resolve())
    parser.add_argument("--tree",type=int)
    parser.add_argument("--limit",type=int,default=100)
    args=parser.parse_args()
    if args.command=="freeze":
        freeze(args.qualified,args.prior,args.optics,args.failed,args.root)
    elif args.command=="record":
        record(args.root,args.limit)
    else:
        worker(args.root,args.tree,args.output)
