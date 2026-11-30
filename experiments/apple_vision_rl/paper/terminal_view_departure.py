"""Preserve the mobile harvest and verify an endpoint-aware stopping envelope."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import LOOKAHEAD_M, MIN_VX, braking_arc, corridor_distances, preview_arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_harvest_trials import checked
from .mobile_map import Grid, blocked_segment
from .route_arc_control import ForwardArc
from .terminal_stop import BRAKE_ACCEL_MPS2, BRAKE_DELAY_SEC
from .terminal_view_mobile import MODE, TREE


SPEED_MARGIN_MPS = .020
STOP_EXTRA_M = .008
END_SPEED_MPS = .052


def stop_length(speed):
    speed=abs(speed)
    return BRAKE_DELAY_SEC*speed+speed*speed/(2.*BRAKE_ACCEL_MPS2)


def end_horizon(remaining, observed, requested):
    speed=max(abs(observed),abs(requested))+SPEED_MARGIN_MPS
    return remaining if stop_length(speed)+STOP_EXTRA_M<=remaining<LOOKAHEAD_M else None


def concatenate_at_start(*paths):
    # The path validator interpolates consecutive poses. Return along each checked arc
    # before appending another so it does not check a spurious link between their ends.
    return [p for i,arc in enumerate(paths) for p in (arc if i==len(paths)-1 else arc+arc[-2::-1])]


def source_row(root):
    trial,=checked(root)["trials"]
    guard=read(Path(trial["guard"]))
    route=read(Path(guard["screening"]))
    row,=[x for x in route["rows"] if x["pose_index"]==route["selected_pose"]]
    return row["egress"]["selected"],route["radius_m"],route["padding_m"]


def replay_terminal(before):
    old=before/"runs"/f"tree_{TREE:03d}_{MODE}"
    mission=read(old/"mission.json")
    stage,=[r for r in mission["navigation"] if r["phase"]=="mobile_with_cargo"]
    if (stage["status"]!="failed" or not stage["path_map_clear"] or not mission.get("harvested") or
            not stage["error"].startswith("Forward preview or stop envelope left")):
        raise ValueError("The measured fault must be the terminal preview after actual cargo acquisition")
    route,radius,padding=source_row(before)
    if abs(route["curvature_m_inv"])>1.e-9:
        raise ValueError("Only a registered straight final segment qualifies")
    model=ForwardArc(tuple(route["path"][0]),route["arc_length_m"],route["curvature_m_inv"],radius)
    meta=mission["manifest"]["mobile_research"]["map"]
    grid=Grid.read(Path(meta["research_yaml"]))
    hull=footprint_rectangle(meta["footprint"],padding)
    raw=old/"nav_truth.jsonl"
    with raw.open() as f:
        samples=[(i,json.loads(t)) for i,t in enumerate(f,1)]
    last=max(i for i,(_,r) in enumerate(samples) if r["permitted"])
    ix,tick=samples[last+1]
    p,w=tick["pose"],tick["measured_twist"]
    yaw=float(Rotation.from_quat(p[3:]).as_euler("xyz")[2])
    remaining=model.length-model.project(p[:2],yaw)[0]
    cmd=model.command(p[:2],yaw,w)
    full=preview_arc(p[:2],yaw,*cmd)
    corrected=preview_arc(p[:2],yaw,*cmd,length=remaining)
    swept=braking_arc(p[:2],yaw,*w)
    hit=blocked_segment(grid,full,hull)
    okay=(hit is not None and blocked_segment(grid,corrected,hull) is None and blocked_segment(grid,swept,hull) is None)
    hit_progress=model.project(hit[:2],hit[2])[0]-model.length if hit is not None else None
    if not okay or hit_progress<=.0 or not .030<remaining<LOOKAHEAD_M or model.can_brake(p[:2],yaw,w):
        raise ValueError("Raw evidence does not isolate a beyond-goal forward preview veto")
    return dict(line=ix,stamp=tick["sim_time_sec"],remaining_m=remaining,observed_twist=w,original_command=cmd,
                blocked_pose=hit,blocked_beyond_goal_m=hit_progress,clipped_corridor_gap_m=float(
                    corridor_distances(corrected,stage["path"]).max()),brake_clear=True,upto_goal_clear=True,
                can_brake_and_be_at_goal=False,route=route,inputs=fingerprints([raw,old/"mission.json",old/"harvest.json",
                    grid.path,grid.image_path,Path(__file__)]))


def freeze(previous,out):
    data=checked(previous)
    proof=replay_terminal(previous)
    alt=read(previous/"switch.json")
    require_hashes(alt["inputs"])
    out.mkdir(parents=True,exist_ok=False)
    p=out/"departure.json"
    save(p,alt|dict(terminal=proof,inputs=alt["inputs"]|proof["inputs"]|fingerprints([previous/"switch.json",previous/"trial.json"]),
        scope="Exploratory replay of the same approved ADVANCE and unchanged picker, with a measured endpoint-aware "
              "preview only after pickup. The original stopping, footprint and load-retention gates are kept."))
    save(out/"switch.json",alt|dict(inputs=alt["inputs"]|fingerprints([p])))
    save(out/"cohort.json",read(previous/"cohort.json"))
    save(out/"trial.json",data|dict(inputs=data["inputs"]|fingerprints([p,out/"switch.json",out/"cohort.json"])))
    print(json.dumps(dict(remaining_m=proof["remaining_m"],blocked_beyond_goal_m=proof["blocked_beyond_goal_m"],
                          line=proof["line"])),flush=True)


def hook(start_pose, stream):
    pending = None

    class EndBound(ForwardArc):
        def command(self,xy,yaw,twist):
            nonlocal pending
            pending=None
            cmd=super().command(xy,yaw,twist)
            if cmd is None or tuple(self.start)!=tuple(start_pose):
                return cmd
            remaining=self.length-self.project(xy,yaw)[0]
            if remaining>=LOOKAHEAD_M:
                return cmd
            vx=max(MIN_VX,min(END_SPEED_MPS,cmd[0]))
            wc=vx*cmd[1]/cmd[0]
            horizon=end_horizon(remaining,twist[0],vx)
            if horizon is None:
                return cmd
            # The next reaction must be clear at the observed twist and the bounded
            # command with speed allowance. The ordinary footprint checker checks all arcs.
            high=max(abs(twist[0]),vx)+SPEED_MARGIN_MPS
            omega=high*wc/vx
            pending=dict(xy=list(xy),yaw=yaw,command=[vx,wc],twist=list(twist),length=horizon,high_speed=high,
                         dynamic_yaw=omega,remaining_m=remaining)
            return vx,wc

    def preview(xy,yaw,speed,wz):
        nonlocal pending
        if pending is None:
            return preview_arc(xy,yaw,speed,wz)
        p=pending
        pending=None
        if p["xy"]!=list(xy) or p["yaw"]!=yaw or p["command"]!=[speed,wz]:
            raise RuntimeError("Endpoint preview is not for the latest actual route sample")
        stream.write(json.dumps(p,allow_nan=False)+"\n")
        return concatenate_at_start(preview_arc(xy,yaw,speed,wz,length=p["length"]),braking_arc(xy,yaw,*p["twist"]),
                                    braking_arc(xy,yaw,p["high_speed"],p["dynamic_yaw"]))

    return EndBound,preview


def run(root,out):
    from . import joint_route_exec,terminal_view_switch

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("No real vehicle or HIL interface in the endpoint-guard experiment")
    data=read(root/"departure.json")
    require_hashes(data["inputs"])
    # Keep logging alongside the run; the normal launch still creates the run directory.
    with out.with_name(out.name+".endpoint_preview.jsonl").open("x",buffering=1) as f:
        model,old=joint_route_exec.ForwardArc,joint_route_exec.preview_arc
        try:
            joint_route_exec.ForwardArc,joint_route_exec.preview_arc=hook(data["terminal"]["route"]["path"][0],f)
            terminal_view_switch.run(root,out)
        finally:
            joint_route_exec.ForwardArc,joint_route_exec.preview_arc=model,old


def batch(root):
    import subprocess
    import sys

    parent=root/"runs"
    parent.mkdir()
    out=parent/f"tree_{TREE:03d}_{MODE}"
    argv=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(out)]
    with out.with_suffix(".log").open("x",buffering=1) as log:
        code=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
    save(out.with_suffix(".exit.json"),dict(argv=argv,tree=TREE,mode=MODE,code=code))
    print(json.dumps(dict(tree=TREE,code=code)),flush=True)


def audit(root,out):
    from .terminal_view_switch import audit as physical

    base=out.with_name("verified_switch_and_cargo.json")
    physical(root,base)
    row=read(base)
    run=root/"runs"/f"tree_{TREE:03d}_{MODE}.endpoint_preview.jsonl"
    with run.open() as f:
        used=[json.loads(l) for l in f]
    if row["mobile"]["full_task"] and not used:
        raise ValueError("The endpoint-aware permit must actually be used in this rollout")
    if any(not 0.<t["length"]<LOOKAHEAD_M or stop_length(t["high_speed"])+STOP_EXTRA_M>t["length"] for t in used):
        raise ValueError("A truncated preview lost its conservative braking margin")
    save(out,dict(inputs=fingerprints([base,run,root/"departure.json",Path(__file__)]),physical=row,
                  modified_terminal_ticks=len(used),last_tick=used[-1] if used else None))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch","audit"))
    for n in ("root","previous","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=n=="root")
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.previous,a.root)
    elif a.action=="run":
        run(a.root,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        audit(a.root,a.output)


if __name__=="__main__":
    main()
