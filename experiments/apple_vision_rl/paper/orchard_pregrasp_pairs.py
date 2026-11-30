"""Collect matched, physically checked view choices before any grasp action."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import FOLDS, fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_phase_probe import MIN_SPACING_NS, RETRACTION_M


SCHEMA = "orchard-native-paired-pregrasp-view-bank-v1"
SEED = 2026112143
CHOICES = ("stay", "retreat")
JAW_OFFSETS_M = (0., -.006, .006)
WAIT_RESERVE_S = 1.5
MAX_CHOICE_S = 8.


def contexts(tree):
    order=sorted(JAW_OFFSETS_M,key=lambda m:digest(SEED,tree,"offset",m))
    flip=digest(SEED,tree,"action")[-1] in "13579bdf"
    return [dict(index=i,jaw_offset_m=m,order=list(CHOICES[::(-1 if (i+flip)%2 else 1)]))
            for i,m in enumerate(order)]


def split(trees):
    ids=sorted(set(trees),key=lambda tree:digest(SEED,"partition",tree))
    if len(ids)<12 or any(t<0 or t>=10_000 for t in ids):
        raise ValueError("Need distinct original-orchard trees, separate from the mobile topology tests")
    n=max(3,len(ids)//5)
    return {fold:value for fold,value in zip(FOLDS,(ids[2*n:],ids[:n],ids[n:2*n]),strict=True)}


def freeze(mechanics,temporal,adapter,root,limit):
    assembly=mechanics.parent/"protocol.json"
    earlier,geometry,other=map(read,(assembly,mechanics,temporal/"protocol.json"))
    if earlier["catalogue"]!=other["catalogue"]:
        raise ValueError("Both established geometry sources must use the same orchard")
    catalogue=Path(earlier["catalogue"])
    chain=Path(other["chain"])
    cat=read(catalogue)
    by_site={r["site"]:r["tree"] for r in cat["sites"]}
    sources=fingerprints([assembly,mechanics,temporal/"protocol.json",catalogue,chain,adapter,Path(__file__)])
    for group in (earlier,geometry,other):
        sources |= group["inputs"]
    require_hashes(sources|cat["fingerprints"])
    parks={}
    for r in geometry["records"]:
        chosen=r.get("selected")
        if chosen and chosen["actions"]:
            parks[r["tree"]]=dict(tree=r["tree"],site=r["site"],park=chosen["station"]["park"],
                                 geometry_basis="frozen MoveIt preflight")
    for j in other["jobs"]:
        receipt=temporal/"attempts"/(j["id"]+".json")
        if not receipt.is_file() or j["tree"] in parks:
            continue
        r=read(receipt)
        if r["counts"]["early"]>0:
            if r["job"]!=j:
                raise ValueError("Station changed since the historical acquisition")
            sources |= fingerprints([receipt])|r["sources"]
            parks[j["tree"]]=dict(tree=j["tree"],site=j["site"],park=j["park"],
                                  geometry_basis="prior measured pregrasp, without prior action scores")
    require_hashes(sources)
    use=sorted(parks,key=lambda tree:digest(SEED,"admission_order",tree))[:limit]
    partitions=split(use)
    fold={n:k for k,ids in partitions.items() for n in ids}
    # Interleave partitions, while keeping each tree intact in one independent world.
    roster=sorted(use,key=lambda tree:digest(SEED,"sim_order",tree))
    jobs=[]
    for tree in roster:
        p=parks[tree]
        if by_site.get(p["site"])!=tree:
            raise ValueError("A catalogued identity changed during enrollment")
        jobs.append(p|dict(id=f"w{tree:03d}",fold=fold[tree],contexts=contexts(tree)))
    root.mkdir(exist_ok=False,parents=True)
    save(root/"protocol.json",dict(schema=SCHEMA,seed=SEED,partitions=partitions,chain=str(chain),
         adapter=str(adapter),catalogue=str(catalogue),inputs=sources,jobs=jobs,retreat_m=RETRACTION_M,
         max_choice_s=MAX_CHOICE_S,camera_reserve_s=WAIT_RESERVE_S,scope="Stationary native open-jaw acquisition. "
         "The sealed test is disjoint for the new head, not necessarily unseen by the foundation checkpoint. "
         "Observed action scores label view utility only, never a grasp or authorized collision."))
    print(json.dumps(dict(trees=len(jobs),by_fold=partitions,scheduled_contexts=len(jobs)*len(JAW_OFFSETS_M))),flush=True)


def collect(arm,job,output):
    from scipy.spatial.transform import Rotation

    from agribot_hil_apple.harvest import pose
    from task_vla_rollout import WholePick, quaternion, xyz
    from task_vla_wire import Action

    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .contact_protocol import OPEN_M
    from .contact_trial import socket
    from .orchard_deadline_harvest import matching_state, plan_duration
    from .stem_match_plan import comparable, pose_gap

    settled=arm.wait_observation()["base_in_world"]
    roll,pitch,yaw=Rotation.from_quat(settled[3:]).as_euler("xyz")
    if (not np.isfinite(settled).all() or math.dist(settled[:2],job["park"][:2])>.06 or
            abs(math.remainder(yaw-job["park"][2],math.tau))>.1 or max(abs(roll),abs(pitch))>.15):
        raise RuntimeError("The private base failed the registered parked envelope")
    models=arm.candidates()
    if len(models)!=1 or len(models[0])!=1:
        raise RuntimeError("An acquisition world must keep exactly the original marked target")
    pick=WholePick(arm,models[0],"left",output/"no_demonstration")
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        target=pick.model
        if arm.task_sites[target]!=job["site"]:
            raise RuntimeError("The measured chain did not retain the registered fruit identity")
        base=arm.wait_observation()["base_in_world"]
        socket0=socket(arm.wait_observation(),target)
        axis=np.asarray(pick.direction,dtype=float)
        lateral=Rotation.from_quat(pick.q).apply([0.,1.,0.])
        if abs(float(np.linalg.norm(axis))-1.)>1e-5 or abs(float(lateral@axis))>1e-5:
            raise RuntimeError("Unusable canonical pregrasp frame")
        stamp=(-1,-1)
        receipts=[]

        def clock():
            return arm.get_clock().now().nanoseconds

        def current():
            t=arm.fk()
            return [*xyz(t.position),*quaternion(t.orientation)]

        def verify(expected):
            scene=arm.wait_observation()
            if (not arm.parking_engaged or not comparable(current(),scene["base_in_world"],expected,base) or
                    math.dist(socket(scene,target),socket0)>.001 or
                    max(abs(z-1.)*OPEN_M for z in arm.opening())>.0004):
                raise RuntimeError("Actuator, vehicle, target or open-jaw state drifted during the pair")

        def move(path,initial,expected):
            if not matching_state(initial,arm.state()):
                raise RuntimeError("The verified path no longer begins at the measured arm state")
            arm.execute(path)
            verify(expected)

        def sample(folder,label,expected):
            nonlocal stamp
            obs=snapshot(pick,folder/(label+".npz"),expected[:3],
                        after=(stamp[0]+MIN_SPACING_NS-1,stamp[1]+MIN_SPACING_NS-1))
            stamp=tuple(obs["matched_ns"])
            verify(expected)
            return obs|dict(phase="pregrasp",socket_world=socket(arm.wait_observation(),target))

        for context in job["contexts"]:
            index=context["index"]
            folder=output/f"context_{index:02d}"
            folder.mkdir()
            origin=[*(pick.target+context["jaw_offset_m"]*lateral),*pick.q]
            away=[*(np.asarray(origin[:3])-RETRACTION_M*axis),*pick.q]
            row=dict(context=context,model=target,origin=origin,body=base,retreat=away,
                     canonical_axis=axis.tolist(),socket_world=socket0,actions={})
            try:
                if pose_gap(current(),origin)[0]>.001:
                    present=arm.state()
                    route=arm.cartesian(present,pose(origin[:3],pick.q))
                    move(route,present,origin)
                verify(origin)
                initial=arm.state()
                outbound=arm.cartesian(initial,pose(away[:3],pick.q))
                middle=finish_state(outbound,initial)
                inbound=arm.cartesian(middle,pose(origin[:3],pick.q))
                reserve=plan_duration(outbound)+plan_duration(inbound)+WAIT_RESERVE_S
                row["reserve_s"]={"stay":WAIT_RESERVE_S,"retreat":reserve}
                if reserve>MAX_CHOICE_S:
                    raise RuntimeError("Round-trip plan plus camera reservation exceeds the fixed view budget")
                row["initial"]=sample(folder,"initial",origin)
                for action in context["order"]:
                    verify(origin)
                    t0=clock()
                    if action=="retreat":
                        move(outbound,initial,away)
                    expected=away if action=="retreat" else origin
                    votes=[sample(folder,f"{action}_{i}",expected) for i in range(2)]
                    if action=="retreat":
                        move(inbound,middle,origin)
                    t1=clock()
                    row["actions"][action]=dict(frames=votes,begin_ns=t0,end_ns=t1,after_tcp=current())
                    if t1<=t0 or t1-t0>MAX_CHOICE_S*1e9:
                        raise RuntimeError("Captured round trip exceeded the same view budget")
                row["status"]="captured"
            except (RuntimeError,TimeoutError,ValueError) as error:
                row.update(status="veto",error=str(error))
                save(folder/"record.json",row)
                raise
            save(folder/"record.json",row)
            receipts.append(str(folder/"record.json"))
            arm.event("pregrasp_choice_pair_recorded",context=index,frames=5,order=context["order"],model=target)
        return dict(site=job["site"],tree=job["tree"],contexts=receipts,physical_can=False,harvest_executed=False)
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def run(root,ident):
    import rclpy
    from full_local import prepare, start_stack
    from .contact_trial import ContactHarvester, add_validation_group

    if (os.environ.get("ROS_LOCALHOST_ONLY"),os.environ.get("ROS_DOMAIN_ID"))!=("1","96"):
        raise RuntimeError("Paired capture is allowed only in the isolated local simulator")
    cfg=read(root/"protocol.json")
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Use the locked acquisition experiment")
    require_hashes(cfg["inputs"])
    job,=[j for j in cfg["jobs"] if j["id"]==ident]
    cat=read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    out=root/ident
    out.mkdir(exist_ok=False)
    scene=out/"scene"
    chain=dict(weights=cfg["chain"],order="learned",budget=14,ik_sec=.32,plan_sec=.75,overview_first=True,ik_priority=True)
    prepare(Path(cat["source"]),scene,True,job["park"],True,paper_sites=[job["site"]],
            paper_chain=chain,wood_cache=Path(cat["wood_cache"]))
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"]=str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,out,True)
            arm=ContactHarvester(scene/"rdk",out)
            try:
                save(out/"summary.json",collect(arm,job,out))
            except Exception as error:
                arm.event("pregrasp_pair_failed",error=str(error))
                raise
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def batch(root):
    from .collect import simulation_slot

    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    index=root/"attempts"
    index.mkdir(exist_ok=True)
    with simulation_slot():
        for j in cfg["jobs"]:
            ident=j["id"]
            summary=index/(ident+".json")
            if summary.exists():
                continue
            out=root/ident
            cmd=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--job",ident]
            print(json.dumps(dict(tree=j["tree"],fold=j["fold"],stage="start")),flush=True)
            console=out.with_suffix(".log")
            with console.open("x",buffering=1) as log:
                rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
            rows=sorted(out.glob("context_*/record.json"))
            status=Counter(read(p)["status"] for p in rows)
            error=read(out/"harvest.json")["events"] if (out/"harvest.json").is_file() else []
            note=next((e["error"] for e in reversed(error) if e["event"]=="pregrasp_pair_failed"),None)
            available=[p for p in [console,out/"scene/world.sdf",out/"scene/rdk/mission.json",out/"harvest.json",
                           out/"arm_commands.jsonl",out/"summary.json",*rows] if p.is_file()]
            save(summary,dict(job=j,exit_code=rc,status=status,records=list(map(str,rows)),inputs=fingerprints(available),error=note))
            print(json.dumps(dict(tree=j["tree"],fold=j["fold"],exit=rc,status=status,error=note)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for key in ("root","mechanics","temporal","adapter"):
        p.add_argument("--"+key,required=key=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--limit",type=int,default=18)
    p.add_argument("--job")
    a=p.parse_args()
    if a.action=="freeze" and all((a.mechanics,a.temporal,a.adapter)) and 12<=a.limit<=24:
        freeze(a.mechanics,a.temporal,a.adapter,a.root,a.limit)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="run" and a.job:
        run(a.root,a.job)
    else:
        p.error("Supply original mechanics and the frozen adapter, or a registered local acquisition")
