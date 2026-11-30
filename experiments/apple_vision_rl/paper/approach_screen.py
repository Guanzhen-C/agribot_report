"""Search native terrain for prospective stations before any contact is observed."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

from scipy.spatial.transform import Rotation

from agribot_hil_apple.arm_preflight import STOW
from .anchored_reach import planning_session
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .grip_capture import candidates
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid
from .park_reach_search import Wood, certify, commands, model_pose, screen_one, wheel_offset
from .terrain_replay import registered_mesh


SCHEMA = "approach-native-terrain-screen-v1"


def run(args):
    cat = read(args.catalogue)
    rows, geometry = candidates(args.repeat, args.joint, file_hash(args.catalogue))
    source = Path(cat["source"])
    grid = Grid.read(Path(geometry["full_map"]))
    require_hashes(cat["fingerprints"] | {str(grid.path):geometry["map_yaml_sha256"],
                                         str(grid.image_path):geometry["map_image_sha256"]})
    terrain, ground, wheels = registered_mesh(source/"world.sdf", source/"vehicle.sdf")
    clearance = wheel_offset(source/"vehicle.sdf")
    terrain_cal = read(args.terrain_calibration)
    median, perturbations = terrain_cal["calibration_median"], terrain_cal["perturbations"]
    forest_file = Path(cat["wood_cache"])
    forest = read(forest_file)
    grid = replace(grid, pixels=grid.collision_projection(forest["vertices_in_world"], forest["triangles"], WOOD_BAND)[0])
    wood = Wood(forest)
    hull = footprint_rectangle(geometry["footprint"], geometry["padding_m"])
    angles = read(args.repeat/"protocol.json")["angles"]
    jobs = []
    for tree in args.trees:
        for fruit in sorted((f for f in cat["sites"] if f["tree"]==tree), key=lambda f:f["site"]):
            named = [r["park"] for r in rows if r["site"]==fruit["site"]]
            named += [p["park"] for p in fruit["candidates"] if grid.covers_footprint(p["park"], hull)][:2]
            pool, total = commands(named, fruit["socket_pose"], grid, geometry["footprint"], args.max_poses)
            case = dict(joints=list(STOW), target=fruit["site"], fruits=[q for q in cat["sites"] if
                        math.dist(q["socket_pose"][:3], fruit["socket_pose"][:3]) < .45])
            jobs.append(dict(tree=tree,site=fruit["site"],candidates=pool[:args.max_poses],candidate_pool=total,case=case))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    inputs = fingerprints([args.catalogue,args.joint/"protocol.json",args.repeat/"protocol.json",args.terrain_calibration,grid.path,
                           grid.image_path,terrain,forest_file,Path(__file__),Path(__file__).with_name("park_reach_search.py"),
                           *[r["proof"] for r in rows if r["tree"] in args.trees]])
    save(root/"plan.json", dict(schema=SCHEMA, inputs=inputs, jobs=jobs, angles=angles, calibration=median,
         perturbations=perturbations, catalogue_sha256=file_hash(args.catalogue), analysis="Only geometry; no Gazebo closure results."))
    records = []
    with planning_session(root, cat) as oracle:
        for job in jobs:
            for index,candidate in enumerate(job["candidates"]):
                park = candidate["park"]
                base = model_pose(ground,wheels,clearance,park,median)
                plan = screen_one(oracle, base, wood, job["case"], angles)
                robust = []
                if "passed" in plan:
                    for residual in perturbations:
                        pose = model_pose(ground,wheels,clearance,park,residual)
                        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
                        if grid.covers_footprint([*pose[:2],yaw], hull):
                            robust.append(certify(oracle, pose, wood, job["case"], plan["passed"]["world_direction"]))
                row = candidate | dict(tree=job["tree"],site=job["site"],index=index,base=base,plan=plan,
                                       robust=robust,passes=sum(q["labels"]==[1]*4 for q in robust))
                records.append(row)
                if "passed" in plan:
                    print(json.dumps(dict(tree=row["tree"],site=row["site"],park=park,perturbed_passes=row["passes"])), flush=True)
    save(root/"results.json", dict(schema=SCHEMA, protocol=str(root/"plan.json"), protocol_sha256=file_hash(root/"plan.json"),
                                  records=records))
    print(json.dumps({t:{"attempted":sum(r["tree"]==t for r in records),
        "passed":sum(r["tree"]==t and "passed" in r["plan"] for r in records)} for t in args.trees}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalogue", "joint", "repeat", "terrain-calibration", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--trees", type=int, nargs="+", required=True)
    parser.add_argument("--max-poses", type=int, default=8, choices=range(4, 21))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
