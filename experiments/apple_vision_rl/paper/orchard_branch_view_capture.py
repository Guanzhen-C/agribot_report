"""Run matched Gazebo observations with the same collision-bearing branch fixture."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import words
from . import orchard_oblique_views as runner
from . import orchard_pose_conditioned_capture as sampled
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_branch_view_design import DESIGN_ADVANCE_M, SCHEMA as DESIGN, SEED, SIDE
from .orchard_phase_gate import VOTE_MARGIN
from .orchard_phase_probe import MAX_SIM_NS, MAX_WALL_NS


SCHEMA = "physical-branch-matched-view-capture-v1"
BRANCH = "paper_branch_occlusion_fixture"
PROFILES = ("clear",*SIDE)
N_SIDES = 24
OFFSETS_M = (DESIGN_ADVANCE_M,.029)


def freeze(design, previous, out):
    d,old = read(design),read(previous)
    if d["schema"]!=DESIGN or old["schema"]!=sampled.SCHEMA:
        raise ValueError("Need geometry-only nominations with the original V49 cameras")
    signed = d["inputs"]|old["inputs"]|fingerprints([design,previous,Path(__file__)])
    require_hashes(signed)
    old_jobs = {j["tree"]:j for j in old["jobs"]}
    jobs = []
    for row in d["rows"]:
        j = row["job"]
        if j["tree"] not in d["pilot"]:
            continue
        if j!=old_jobs[j["tree"]] or row["status"]!="paired":
            raise ValueError("Branches must be compared on the same locked tree and park")
        offsets = sorted(OFFSETS_M,key=lambda x:digest(SEED,j["tree"],"offset",x))
        order = sorted(runner.MENU,key=lambda k:digest(SEED,j["tree"],"view",k))
        contexts = [dict(index=i,advance_m=x,order=order[i:]+order[:i]) for i,x in enumerate(offsets)]
        for k in PROFILES:
            jobs.append(j|dict(id=j["id"]+"_"+k,profile=k,fixture=row["proposals"].get(k),
                              contexts=contexts,geometry=str(design),anchor=row["canonical_world"]))
    if not jobs or len({j["tree"] for j in jobs})!=len(d["pilot"]):
        raise ValueError("The geometry registration did not produce any complete matched sets")
    jobs.sort(key=lambda j:digest(SEED,"fixture order",j["id"]))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(schema=SCHEMA,jobs=jobs,inputs=signed,tree_ids=d["pilot"],
         menu=list(runner.MENU),offsets_m=OFFSETS_M,vote_margin=VOTE_MARGIN,
         adapter=old["adapter"],chain=old["chain"],geometry=str(design),
         max_sim_ns=MAX_SIM_NS,max_wall_ns=MAX_WALL_NS,canonical_tolerance_m=sampled.CANONICAL_M,
         scope="Known-tree controlled Gazebo fixtures; same fruit, offsets and intervention order. "
               "Branches contribute real rendered and physical geometry. No grasp or driving in this assay."))
    print(json.dumps(dict(trees=d["pilot"],jobs=[j["id"] for j in jobs])),flush=True)


def branch_mesh(fixture):
    length, radius = (fixture[x] for x in ("length_m","radius_m"))
    xyz = np.asarray(fixture["pose"],dtype=float)
    if (xyz.shape!=(7,) or not np.isfinite(xyz).all() or abs(np.linalg.norm(xyz[3:])-1.)>1e-8 or
            not .024<=length<=.05 or not .002<=radius<=.006):
        raise ValueError("Control fixture is outside the registered physical dimensions")
    r = radius/math.cos(math.pi/N_SIDES)
    angles = np.arange(N_SIDES)*math.tau/N_SIDES
    ring = r*np.c_[np.cos(angles),np.sin(angles)]
    bottom = np.c_[ring,np.full(N_SIDES,-length/2)]
    top = np.c_[ring,np.full(N_SIDES,length/2)]
    vertices = Rotation.from_quat(xyz[3:]).apply(np.vstack((bottom,top,[0.,0.,-length/2],[0.,0.,length/2])))+xyz[:3]
    low, high = 2*N_SIDES, 2*N_SIDES+1
    triangles = []
    for i in range(N_SIDES):
        j = (i+1)%N_SIDES
        triangles.extend(((i,j,i+N_SIDES),(j,j+N_SIDES,i+N_SIDES),(low,j,i),(high,i+N_SIDES,j+N_SIDES)))
    return vertices, np.asarray(triangles)


def install(scene,job):
    world_path, environment = scene/"world.sdf",scene/"rdk/arm_environment.json"
    if world_path.is_symlink() or environment.is_symlink():
        raise RuntimeError("The branch may only be added to private generated scene files")
    keys = fingerprints([world_path,environment])
    fixture = job["fixture"]
    if fixture is not None:
        vertices,triangles = branch_mesh(fixture)
        tree = ET.parse(world_path)
        world = tree.find("world")
        if world.find(f"model[@name='{BRANCH}']") is not None:
            raise ValueError("Found an unregistered second branch fixture")
        geometry = ET.fromstring(f"""<model name="{BRANCH}"><static>true</static><pose/><link name="twig">
          <collision name="wood"><geometry><cylinder><radius/><length/></cylinder></geometry></collision>
          <visual name="wood"><geometry><cylinder><radius/><length/></cylinder></geometry>
          <material><ambient>.24 .16 .08 1</ambient><diffuse>.31 .22 .12 1</diffuse>
          <specular>.06 .05 .04 1</specular></material></visual>
          </link></model>""")
        p = fixture["pose"]
        geometry.find("pose").text = words([*p[:3],*Rotation.from_quat(p[3:]).as_euler("xyz")])
        for kind in ("collision","visual"):
            cylinder = geometry.find(f"link/{kind}/geometry/cylinder")
            cylinder.find("radius").text = str(fixture["radius_m"])
            cylinder.find("length").text = str(fixture["length_m"])
        world.append(geometry)
        tree.write(world_path,encoding="utf-8")
        env = read(environment)
        env["triangles"].extend((triangles+len(env["vertices_in_world"])).tolist())
        env["vertices_in_world"].extend(vertices.tolist())
        with environment.open("w") as f:
            json.dump(env,f,allow_nan=False)
    save(scene/"branch_fixture.json",dict(job=job["id"],tree=job["tree"],profile=job["profile"],
         fixture=fixture,before_hashes=keys,inputs=fingerprints([world_path,environment]),
         scope="Same cylinder dimensions in physical Gazebo collider and rendered twig. MoveIt uses "
               "a conservative circumscribed triangle mesh with the same end caps and pose."))


@contextmanager
def scoped_runner():
    captured = runner.SCHEMA,runner.measure,runner.__spec__
    runner.SCHEMA,runner.measure,runner.__spec__ = SCHEMA,sampled.measure,__spec__
    try:
        yield
    finally:
        runner.SCHEMA,runner.measure,runner.__spec__ = captured


def run(root, ident):
    import full_local

    protocol = read(root/"protocol.json")
    job, = [j for j in protocol["jobs"] if j["id"]==ident]
    prepare = full_local.prepare

    def private_scene(source,scene,*args,**kwargs):
        manifest = prepare(source,scene,*args,**kwargs)
        install(scene,job)
        return manifest

    full_local.prepare = private_scene
    try:
        runner.run(root,ident)
    finally:
        full_local.prepare = prepare


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for key in ("root","design","previous"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    p.add_argument("--job")
    a = p.parse_args()
    if a.action=="freeze" and a.design and a.previous:
        freeze(a.design,a.previous,a.root)
    else:
        with scoped_runner():
            if a.action=="batch":
                runner.batch(a.root)
            elif a.action=="run" and a.job:
                run(a.root,a.job)
            else:
                p.error("Provide the two locked inputs or a registered job")
