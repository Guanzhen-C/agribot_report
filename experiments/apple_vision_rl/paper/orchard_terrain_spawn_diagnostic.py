"""Replay an unchanged route with a terrain-relative, Z-only simulator spawn."""

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_guarded_mobile as study, orchard_guarded_validation_scene as scene
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_oblique_mobile import METHOD, out_path
from .terrain_replay import WHEELS, registered_mesh


SCHEMA = "orchard_terrain_relative_drop_clearance_v55"
CLEARANCE_M = .012
LARGEST_CORRECTION_M = .13


def wheel_clearance(world,vehicle,pose):
    """Use the actual collision cylinders, not the rendered tires or a flat-ground prior."""
    path,ground,_ = registered_mesh(world)
    x,y,z,roll,pitch,yaw = pose
    if roll or pitch or not np.isfinite(pose).all():
        raise ValueError("The existing world must have a level initial model orientation")
    base = Rotation.from_euler("z",yaw)
    data = []
    for name in WHEELS:
        link = vehicle.find(f"link[@name='{name}']")
        tyre = link.find("collision[@name='wheel_collision']")
        cylinder = tyre.find("geometry/cylinder")
        local = [float(v) for v in link.findtext("pose").split()]
        off = [float(v) for v in tyre.findtext("pose","0 0 0 0 0 0").split()]
        if link.find("pose").get("relative_to")!="__model__" or tyre.find("pose").get("relative_to") is not None:
            raise ValueError("The original wheel collision transforms are not expressible in the vehicle frame")
        link_rot = Rotation.from_euler("xyz",local[3:])
        along = (base*link_rot*Rotation.from_euler("xyz",off[3:])).apply([0.,0.,1.])
        r,l = (float(cylinder.findtext(k)) for k in ("radius","length"))
        upward = math.hypot(*along[:2])*r+.5*l*abs(along[2])
        loc = base.apply(np.asarray(local[:3])+link_rot.apply(off[:3]))
        terrain = ground.height(np.array([x,y])+loc[:2])
        bottom = float(loc[2]-upward)
        data.append(dict(wheel=name,surface_m=terrain,bottom_in_model_m=bottom,drop_m=z+bottom-terrain))
    return path,data


def corrected_height(data):
    levels = [p["surface_m"]-p["bottom_in_model_m"] for p in data]
    if len(levels)!=4 or not np.isfinite(levels).all():
        raise ValueError("Require finite original support for all four wheels")
    return max(levels)+CLEARANCE_M


def adjust(where,args):
    world,mission = where/"world.sdf",where/"rdk/mission.json"
    tree = ET.parse(world)
    vehicle = tree.find("world/model[@name='hil_ackermann']")
    node = vehicle.find("pose")
    before = [float(s) for s in node.text.split()]
    h = read(mission)
    if (h["can_required_for_motion"] or h["hpm6750_enabled"] or args.parked_only or
            before[:2]!=list(args.start[:2]) or before[5]!=args.start[2] or
            h["spawn"]!=[*before[:3],before[5]]):
        raise ValueError("Height diagnostic may not change an unregistered XY or physical mission")
    terrain,wheels = wheel_clearance(world,vehicle,before)
    after = list(before)
    after[2] = corrected_height(wheels)
    reduction = before[2]-after[2]
    if not .045<=reduction<=LARGEST_CORRECTION_M or min(w["drop_m"] for w in wheels)<.07:
        raise ValueError("Only the previously observed high-drop spawn qualifies for this diagnostic")
    node.text = " ".join(map(str,after))
    h["spawn"][2] = after[2]
    original_map = where/"navigation_map/map.pgm"
    before_hashes = fingerprints([world,mission,original_map])
    # Both files are newly generated in the private trial, not links to production.
    if world.is_symlink() or mission.is_symlink():
        raise ValueError("Cannot change shared source files")
    tree.write(world,encoding="utf-8")
    world_manifest = mission.with_suffix(".terrain.json")
    save(world_manifest,h)
    world_manifest.replace(mission)
    save(where/"terrain_spawn.json",dict(schema=SCHEMA,before=before,after=after,wheels=wheels,
         final_drop_m=[w["drop_m"]-reduction for w in wheels],before_hashes=before_hashes,
         inputs=fingerprints([world,mission,terrain,original_map]),
         scope="Initial spawn altitude only; original map, route, sensors, policy and settling criteria."))


def freeze(prior,out):
    source,report = prior/"protocol.json",prior/"startup_verified.json"
    cfg,trace = read(source),read(report)
    used = ("plus_geometry","plus_learned")
    recorded = {r["job"]:r for r in trace["rows"]}
    if any(recorded[k]["phase"] not in {"startup_joint_settle_timeout","has_runtime_harvest_trace"} for k in used):
        raise ValueError("Need the original stopped start for both roles")
    inputs = cfg["inputs"]|trace["inputs"]|fingerprints([source,report,Path(__file__)])
    require_hashes(inputs)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    for old in cfg["jobs"]:
        if old["id"] not in used:
            continue
        pre = Path(old["branch"])
        root = out/old["id"]/pre.name
        key = Path(f"tree_{old['tree']:03d}")/METHOD
        (root/key).mkdir(parents=True)
        c,h,t = root/"comparison.json",root/key/"cohort.json",root/key/"trial.json"
        save(c,read(pre/c.name)|dict(inputs=inputs,terrain_spawn_schema=SCHEMA))
        save(h,read(pre/key/h.name))
        run = read(pre/key/t.name)
        save(t,run|dict(inputs=run["inputs"]|fingerprints([c,h])))
        jobs.append(old|dict(branch=str(root),arm="rank_gate",inputs=fingerprints([c,h,t])))
    save(out/"protocol.json",cfg|dict(inputs=inputs,jobs=jobs,terrain_spawn_schema=SCHEMA,
          scope="New-to-model central-leader tree; paired diagnostic changes only vertical spawn clearance."))


@contextmanager
def install():
    from . import mobile_trial

    previous = mobile_trial.prepare_mobile

    def prepare(catalogue,args,private):
        data = previous(catalogue,args,private)
        adjust(private,args)
        return data

    mobile_trial.prepare_mobile = prepare
    try:
        yield
    finally:
        mobile_trial.prepare_mobile = previous


def audit(root,out):
    from .orchard_single_path_evidence import audit as compare

    p = read(root/"protocol.json")
    signed = p["inputs"]|fingerprints([root/"protocol.json"])
    for job in p["jobs"]:
        path = out_path(job)/"scene/terrain_spawn.json"
        a = read(path)
        require_hashes(a["inputs"])
        b,c = a["before"],a["after"]
        if (a["schema"]!=SCHEMA or b[:2]!=c[:2] or b[3:]!=c[3:] or corrected_height(a["wheels"])!=c[2] or
                not math.isclose(min(a["final_drop_m"]),CLEARANCE_M,abs_tol=1e-9)):
            raise ValueError("Terrain-based startup transform cannot be reproduced")
        signed |= a["inputs"]|fingerprints([path])
    compare(root,out)
    save(out/"spawn_verified.json",dict(inputs=signed|fingerprints([out/"verified.json"]),scope=SCHEMA))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","prior","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.prior,a.root)
    elif a.command=="batch":
        study.__spec__ = __spec__
        study.batch(a.root)
    elif a.command=="run":
        if ((os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1") or
                read(a.root/"protocol.json")["terrain_spawn_schema"]!=SCHEMA):
            raise RuntimeError("This diagnostic is restricted to the private Gazebo launch")
        with scene.private_validation(),install():
            study.run(a.root,a.job)
    else:
        audit(a.root,a.output)
