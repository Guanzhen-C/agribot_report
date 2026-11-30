"""Compare map-preview and fixed pacing on one unchanged loaded orchard route."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import MAX_VX
from .heldout_results import unique
from .joint_routes import arc
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE
from .terrain_replay import WHEELS, registered_mesh, support


SCHEMA = "orchard-registered-wheel-support-pacing-v1"
CONDITIONS = ("preview","fixed","nominal")
STEP_M = .02
PREVIEW_M = .13
FIXED_MPS = .057
MIN_PREVIEW_MPS = .052
LOW_WARP_RAD = .026
HIGH_WARP_RAD = .057
POSE_OFFSETS = ((0.,0.),(-.022,0.),(.022,0.),(0.,-.025),(0.,.025),
                (-.022,-.025),(.022,.025),(-.022,.025),(.022,-.025))


def record_pose(pose):
    x,y,*_ = pose
    return [x,y,float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])]


def perturb(pose, lateral, heading):
    x,y,yaw = pose
    return [x-lateral*math.sin(yaw),y+lateral*math.cos(yaw),math.remainder(yaw+heading,math.tau)]


def profile(ground, wheels, edge):
    length = edge["arc_length_m"]
    distances = np.linspace(-.06,length,math.ceil((length+.06)/STEP_M)+1)
    values = []
    for d in distances:
        pose = arc(edge["path"][0],edge["curvature_m_inv"],d)
        nominal = support(ground,wheels,*pose)
        worst = max(abs(support(ground,wheels,*perturb(pose,y,q))["nonplanar_twist_rad"]) for y,q in POSE_OFFSETS)
        values.append(dict(along_m=float(d),pose=pose,warp_bound_rad=worst,
                           wheel_heights_m=nominal["wheel_ground_m"],nominal_twist_rad=nominal["nonplanar_twist_rad"]))
    return values


def speed_at(rows, along):
    distances = [a["along_m"] for a in rows]
    warps = [a["warp_bound_rad"] for a in rows]
    end = along+PREVIEW_M
    trend = [float(np.interp(x,distances,warps)) for x in (along,end)]
    maximum = max([*trend,*(w for d,w in zip(distances,warps,strict=True) if along < d < end)])
    severity = min(1.,max(0.,(maximum-LOW_WARP_RAD)/(HIGH_WARP_RAD-LOW_WARP_RAD)))
    return MAX_VX-severity*(MAX_VX-MIN_PREVIEW_MPS),maximum


def contact_trace(directory, mesh, wheels, source):
    nav, contacts = directory/"nav_truth.jsonl",directory/"base_contacts.jsonl"
    rows, taken = [], []
    start = min(x["sim_time_sec"] for x in source["track"])
    end = source["first_violation"]["sim_time_sec"]
    with nav.open() as stream:
        for i,line in enumerate(stream,1):
            tick = json.loads(line)
            if start<=tick["sim_time_sec"]<=end and tick["permitted"]:
                r = support(mesh,wheels,*record_pose(tick["pose"]))
                rows.append(dict(line=i,t=tick["sim_time_sec"],**r))
    with contacts.open() as stream:
        for i,line in enumerate(stream,1):
            entry = json.loads(line)
            wh = entry["topic"].rsplit("/",1)[-1]
            if start<=entry["sim_ns"]*1e-9<=end and wh in WHEELS:
                taken.append(dict(line=i,sim_ns=entry["sim_ns"],wheel=wh,contact=any(
                    "ground_collision" in " ".join(x) for x in entry["pairs"])))
    counts = {w:dict(Counter("ground" if e["contact"] else "empty" for e in taken if e["wheel"]==w)) for w in WHEELS}
    return dict(samples=rows,journal=taken,counts=counts,inputs=fingerprints([nav,contacts]))


def freeze(previous, root):
    from .orchard_source_clock_park import CLOCK_SCHEMA

    source = previous/"clock_verified/observed"
    conf = read(source/"comparison.json")
    prior = read(previous/"egress_diagnostics.json")
    require_hashes(conf["inputs"]|prior["inputs"])
    if conf["clock_schema"]!=CLOCK_SCHEMA or conf["sensor_lag_s"]!=0.:
        raise ValueError("Expected the split-clock native run without induced delay")
    row, = [r for r in conf["rows"] if r["final_status"]=="scheduled"]
    tree = row["tree"]
    slug = f"tree_{tree:03d}"
    origin = source/slug/"learned"
    original = origin/"runs"/f"{slug}_{WRIST_MODE}"
    near = read(origin/"trial.json")
    require_hashes(near["inputs"])
    guard = Path(near["trials"][0]["guard"])
    route = Path(read(guard)["screening"])
    selected = read(route)["rows"][0]["egress"]["selected"]
    world = original/"scene/world.sdf"
    mesh_file, mesh, wheels = registered_mesh(world)
    contacts = contact_trace(original,mesh,wheels,prior)
    wheel_support = profile(mesh,wheels,selected)
    root.mkdir(parents=True,exist_ok=False)
    file = root/"wheel_support.json"
    hash_set = fingerprints([Path(__file__),source/"comparison.json",origin/"trial.json",
                             previous/"egress_diagnostics.json",route,guard,world,mesh_file])
    save(file,dict(schema=SCHEMA,inputs=hash_set|contacts["inputs"],site=row["site"],tree=tree,
         edge=selected,mesh=str(mesh_file),offsets=wheels.tolist(),geometry=wheel_support,controls=list(CONDITIONS),
         measured_prior=contacts,reference_run=str(original),simulated_only=True,
         scope="Known geometry of this private Gazebo world. Four-wheel contact is not inferred from the surface alone. "
               "Three frozen full runs retain exact ingress, park and loaded goal. Both paced controls retain curvature, "
               "native preview and endpoint guards."))
    for condition in CONDITIONS:
        branch = root/condition
        trial = branch/slug/"learned"
        trial.mkdir(parents=True)
        p = branch/"comparison.json"
        new = hash_set|fingerprints([file])
        save(p,conf|dict(inputs=conf["inputs"]|new,terrain_study=str(file),pace=condition,
             scope="Same-fruit postdiagnostic forward pace comparison. Endpoint and safety acceptance unchanged."))
        save(trial/"cohort.json",read(origin/"cohort.json"))
        save(trial/"trial.json",near|dict(inputs=near["inputs"]|new|fingerprints([p,trial/"cohort.json"])))
    print(json.dumps(dict(contact_counts=contacts["counts"],max_warp_rad=max(x["warp_bound_rad"] for x in wheel_support),
                          conditions=CONDITIONS)),flush=True)


def paced(base, start, terrain, condition, stream):
    class Pace(base):
        def command(self, xy, yaw, twist):
            native = super().command(xy,yaw,twist)
            if native is None or tuple(self.start)!=tuple(start):
                return native
            along = self.project(xy,yaw)[0]
            geometry_cap, warp = speed_at(terrain,along)
            cap = dict(preview=geometry_cap,fixed=FIXED_MPS,nominal=MAX_VX)[condition]
            v,w = native
            rate = min(v,cap)/v
            command = [v*rate,w*rate]
            stream.write(json.dumps(dict(pose=[*xy,yaw],along_m=along,measured_twist=list(twist),
                                        native_command=list(native),requested=command,warp_rad=warp,
                                        prospective_limit_mps=cap,condition=condition))+"\n")
            return tuple(command)

    return Pace


def trial(root, output):
    from . import orchard_source_clock_park, terminal_view_departure

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Software-only terrain experiment")
    settings = read(root/"comparison.json")
    require_hashes(settings["inputs"])
    c = settings["pace"]
    fit = read(Path(settings["terrain_study"]))
    require_hashes(fit["inputs"])
    if fit["schema"]!=SCHEMA or c not in CONDITIONS:
        raise ValueError("Expected a frozen same-route condition")
    edge = fit["edge"]["path"][0]
    old_hook = terminal_view_departure.hook
    old_arc = terminal_view_departure.ForwardArc
    with output.with_name(output.name+".pace.jsonl").open("x",buffering=1) as fp:
        def hook(start, stream):
            if start!=edge:
                raise ValueError("A requested terrain pace cannot use a different departure path")
            terminal_view_departure.ForwardArc = paced(old_arc,start,fit["geometry"],c,fp)
            try:
                return old_hook(start,stream)
            finally:
                terminal_view_departure.ForwardArc = old_arc

        try:
            terminal_view_departure.hook = hook
            orchard_source_clock_park.trial(root,output)
        finally:
            terminal_view_departure.hook = old_hook


def batch(root):
    for c in CONDITIONS:
        branch = root/c
        cfg = read(branch/"comparison.json")
        row, = [x for x in cfg["rows"] if x["final_status"]=="scheduled"]
        tree = row["tree"]
        runs = branch/f"tree_{tree:03d}"/"learned"/"runs"
        runs.mkdir()
        out = runs/f"tree_{tree:03d}_{WRIST_MODE}"
        cmd = [sys.executable,"-m",__spec__.name,"trial","--root",str(branch),"--output",str(out)]
        print(json.dumps(dict(condition=c,stage="starting")),flush=True)
        with out.with_suffix(".log").open("x",buffering=1) as stream:
            code = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
        save(out.with_suffix(".exit.json"),dict(argv=cmd,tree=tree,mode=WRIST_MODE,code=code))
        print(json.dumps(dict(condition=c,exit=code)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","trial"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--previous",type=lambda s:Path(s).resolve())
    p.add_argument("--output",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.action=="freeze" and a.previous:
        freeze(a.previous,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="trial" and a.output:
        trial(a.root,a.output)
    else:
        p.error("Supply the earlier measured route failure or a new run output")


if __name__=="__main__":
    main()
