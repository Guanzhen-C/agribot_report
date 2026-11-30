"""Register independent native orchard targets and acquire their first real sensor cues."""

import argparse
from collections import Counter,defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import mobile_harvest_search as station
from .approach_capture import fingerprints,require_hashes
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER
from .heldout_orchard import screen_roads
from .joint_stations import LEG_M,WOOD_BAND,digest,footprint_rectangle,read,save,snap
from .mobile_map import Grid


SCHEMA = "independent-orchard-transfer-before-outcomes-v1"
SEED = 2026112112
DETECTOR_ONLY_BUDGET = 28
STATION_BUDGET = 10
GEO_BUDGET = 230


def adoptable_sites(catalogue):
    eligible = defaultdict(list)
    for site in catalogue["sites"]:
        if (.51 <= site["socket_pose"][2] <= .81 and site["site"].startswith("background_")):
            eligible[site["tree"]].append(site)
    return eligible


def register_targets(catalogue, previous, history, v30, historical_cases):
    exposure = previous["exposure"]
    all_exposure = set().union(*map(set,exposure.values()))
    excluded = {r["tree"] for r in v30["trials"]+history["trials"]}
    excluded |= set().union(*(set(exposure[k]) for k in ("local_vla","arm_ranker","stem","prior_pair_and_mobile")))
    excluded |= {r["tree"] for r in previous["trials"] if r["audit_group"]=="fit"}
    detector = set(exposure["detector_labels"])|set(exposure["detector"])
    prior_camera = {r["tree"] for r in previous["trials"]}|set(exposure["prior_active"])
    eligible = adoptable_sites(catalogue)
    strict = [t for t in eligible if t not in all_exposure|excluded]
    detector_only = [t for t in eligible if t in detector and t not in excluded|prior_camera]
    ordered = lambda group:sorted(group,key=lambda t:digest(SEED,"tree",t))
    tasks = [(t,"no_prior_fit_or_search") for t in ordered(strict)]+[
             (t,"detector_exposed_only") for t in ordered(detector_only)[:DETECTOR_ONLY_BUDGET]]
    if not strict or len(detector_only)<DETECTOR_ONLY_BUDGET:
        raise ValueError("Do not change the requested fresh tree census")
    rows = []
    for tree,split in tasks:
        reuse = next((r["site"] for r in historical_cases if r["tree"]==tree and r["audit_group"]=="strict"),None)
        options = sorted(eligible[tree],key=lambda r:(r["site"]!=reuse,
            abs(r["socket_pose"][2]-.67),digest(SEED,"fruit",r["site"])))
        rows.append(dict(tree=tree,stratum=split,site=options[0]["site"],
              previously_captured=bool(reuse),ever_in_detector_labels=tree in detector))
    return rows,dict(eligible=len(eligible),strict=len(strict),detector_exposed_pool=len(detector_only),
                     forbidden_task_model_or_test_trees=sorted(excluded))


def pocket_distance(point,pockets):
    # Compare both orchard aisle sides without changing the vehicle or a measured target.
    return min(math.dist((point[0],abs(point[1]),point[2]),(a[0],abs(a[1]),a[2])) for a in pockets)


def find_parks(item, seeds, grid, geometry, predictions, pockets):
    footprint,padding,radius = (geometry[n] for n in ("footprint","padding_m","radius_m"))
    hull = footprint_rectangle(footprint,padding)
    through = footprint_rectangle(footprint,padding,LEG_M,LEG_M)
    target = np.asarray(item["socket_pose"][:3])
    raw,seen = [],set()
    for proposal in station.searchable(item,seeds):
        pose = snap(proposal,grid)
        if tuple(pose) in seen:
            continue
        seen.add(tuple(pose))
        point = Rotation.from_euler("z",pose[2]).inv().apply(target-[*pose[:2],.05])
        shoulder = math.dist(point+[0.,0.,.02],LITE6_SHOULDER)
        if not (.22 <= shoulder <= .60 and grid.covers_footprint(pose,hull)):
            continue
        straight = grid.covers_footprint(pose,through)
        rank = pocket_distance(point,pockets)+.05*float(not straight)
        raw.append((rank,pose,straight))
    candidates,stats = [],Counter(grid_parks=len(raw))
    for rank,pose,straight in sorted(raw,key=lambda r:(r[0],r[1])):
        if stats["prechecks"]==GEO_BUDGET:
            break
        if any(station.near_park(pose,r["park"]) for r in candidates):
            continue
        stats["prechecks"]+=1
        try:
            anchors = predictions(pose)
        except ValueError:
            stats["terrain_rejected"]+=1
            continue
        if not all(grid.covers_footprint(station.physical_park(b),hull) for b in anchors):
            stats["footprint_under_residual_rejected"]+=1
            continue
        if not all(station.view_envelope(b,item) for b in anchors):
            stats["mounted_view_envelope_rejected"]+=1
            continue
        roads=screen_roads(grid,footprint,padding,pose,radius)
        if roads is None:
            stats["road_rejected"]+=1
            continue
        candidates.append(dict(site=item["site"],park=pose,bases=anchors,rank=rank,straight=straight,**roads))
        if len(candidates)==STATION_BUDGET:
            break
    return candidates,stats


def freeze(prior, v25, v30, views, map_file, output):
    from .park_reach_search import model_pose,wheel_offset
    from .terrain_replay import registered_mesh

    allp = (prior, v25/"roster.json",v25/"geometry.json",v25/"arm_screen.json",v30/"roster.json",
            v30/"geometry.json",v30/"screen.json",views/"protocol.json",map_file)
    broad,hist,old_g,old_arm,used,new_g,new_arm,photos,mp = [read(p) for p in allp]
    require_hashes({k:v for d in (broad,hist,old_g,old_arm,used,new_g,new_arm,photos) for k,v in d["inputs"].items()})
    catp=Path(photos["catalogue"])
    cat=read(catp)
    require_hashes(cat["fingerprints"])
    if (photos["inputs"].get(str(prior))!=file_hash(prior) or mp["catalog_sha256"]!=file_hash(catp)
         or any(d["catalogue"]!=str(catp) for d in (old_g,new_g))):
        raise ValueError("The cohorts and native planner must share the same orchard")
    trial,census=register_targets(cat,broad,hist,used,photos["cases"])
    source = Path(cat["source"])
    woodp = Path(cat["wood_cache"])
    forest=read(woodp)
    grid=Grid.read(Path(mp["full_map"]))
    require_hashes({str(grid.path):mp["map_yaml_sha256"],str(grid.image_path):mp["map_image_sha256"]})
    grid.verify_parent(Grid.read(source/"rdk/map.yaml"))
    cells=replace(grid,pixels=grid.collision_projection(forest["vertices_in_world"],forest["triangles"],WOOD_BAND)[0])
    terrain,ground,wheels=registered_mesh(source/"world.sdf",source/"vehicle.sdf")
    rim=wheel_offset(source/"vehicle.sdf")
    navp=source/"rdk/nav2.yaml"
    generated = yaml.safe_load(navp.read_text())["planner_server"]["ros__parameters"]["GridBased"]
    if generated["motion_model_for_search"]!="DUBIN":
        raise ValueError("Preserve the validated forward-only planner")
    geometry=dict(footprint=mp["footprint"],padding_m=mp["padding_m"],radius_m=generated["minimum_turning_radius"])
    photos_seed={r["tree"]:r["proposals"] for r in broad["trials"]}
    sites={s["site"]:s for s in cat["sites"]}
    pockets=[]; donors=[]
    for g, arm, nominated in ((old_g,old_arm,[97,234]),(new_g,new_arm,[289])):
        index={r["tree"]:r for r in g["records"]}
        for t in nominated:
            row, = [r for r in arm["records"] if r["tree"]==t]
            park=index[t]["proposals"][row["selected"]]
            nominal=park["bases"][0]
            socket=sites[park["site"]]["socket_pose"][:3]
            pockets.append(Rotation.from_quat(nominal[3:]).inv().apply(np.subtract(socket,nominal[:3])).tolist())
            donors.append(dict(tree=t,site=park["site"],station=park["park"]))
    if {r["tree"] for r in trial}&{r["tree"] for r in donors}:
        raise ValueError("A parking prior donor leaked into validation")
    residuals=new_g["profiles"]
    files=fingerprints([Path(__file__),Path(station.__file__),*allp,catp,woodp,terrain,navp,grid.path,grid.image_path])
    output.mkdir(parents=True,exist_ok=False)
    registration=output/"registration.json"
    save(registration,dict(schema=SCHEMA,inputs=files,catalogue=str(catp),seed=SEED,census=census,targets=trial,
         support_pockets=pockets,pocket_donors=donors,body_profiles=residuals,**geometry,
         scope="Targets fixed before new pose screening. Detector-only exposure is reported separately."))
    records=[]
    for task in trial:
        site=sites[task["site"]]
        seeds=[o["park"] for o in photos_seed.get(task["tree"],[]) if o["site"]==site["site"]]
        bases=lambda p:[model_pose(ground,wheels,rim,p,r["residual"]) for r in residuals]
        proposals,counts=find_parks(site,seeds,cells,geometry,bases,pockets)
        records.append(task|dict(group="first_mobile_screen",proposals=proposals,counts=counts))
        print(json.dumps(dict(tree=task["tree"],stratum=task["stratum"],n=len(proposals),counts=counts)),flush=True)
    arm=output/"screening"
    arm.mkdir()
    save(arm/"geometry.json",dict(schema=station.SCHEMA,inputs=files|fingerprints([registration]),catalogue=str(catp),
         records=records,profiles=residuals,padding_m=geometry["padding_m"],radius_m=geometry["radius_m"]))


def capture(root, destination):
    import rclpy
    from simulate import gazebo
    from .body_capture import observe,render_scene
    from .broad_wrist_cohort import visible_prompt
    from .survey import Probe

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise ValueError("Use the isolated probe renderer")
    base=root/"screening"
    registration,layout,validation=(root/"registration.json",base/"geometry.json",base/"screen.json")
    master,geom,arm=[read(p) for p in (registration,layout,validation)]
    require_hashes(master["inputs"]|geom["inputs"]|arm["inputs"])
    cat=read(Path(master["catalogue"]))
    require_hashes(cat["fingerprints"])
    src=Path(cat["source"])
    items={r["site"]:r for r in cat["sites"]}
    destination.mkdir(parents=True,exist_ok=False)
    world=destination/"world.sdf"
    render_scene(src,world,True)
    rows=[]
    rclpy.init()
    probe=Probe()
    try:
        with gazebo(destination,destination/"log.txt") as (process,_):
            probe.wait_for_simulator()
            for planned,config in zip(arm["records"],geom["records"],strict=True):
                if (planned["tree"],planned["site"])!=(config["tree"],config["site"]):
                    raise ValueError("Unexpected mobile arm census")
                tree,name,index=planned["tree"],planned["site"],planned["selected"]
                row=dict(tree=tree,site=name,station=index,stratum=config["stratum"])
                if index is None:
                    rows.append(row|dict(status="no_station"))
                    continue
                if process.poll() is not None:
                    raise RuntimeError("Gazebo probe stopped")
                choice=config["proposals"][index]
                frame,_=observe(probe,dict(base=choice["bases"][0]),items[name])
                point=station.canopy_point(items[name],frame["measured_base"])
                cue=visible_prompt(frame["rgb"],frame["depth_m"],frame["camera_in_base"],frame["fov"],point)
                filename=destination/f"tree_{tree:03d}_front.npz"
                np.savez_compressed(filename,**frame)
                row.update(path=str(filename),sha256=file_hash(filename),base=frame["measured_base"])
                if cue is None:
                    row["status"]="target_not_optically_promptable"
                else:
                    row.update(status="captured",pixel=cue[0],cue=cue[1].tolist())
                rows.append(row)
                print(json.dumps(dict(tree=tree,status=row["status"])),flush=True)
    finally:
        probe.destroy_node()
        rclpy.try_shutdown()
    inputs=fingerprints([Path(__file__),registration,layout,validation,world,*[Path(r["path"]) for r in rows if "path" in r]])
    save(destination/"summary.json",dict(schema=SCHEMA,inputs=inputs,rows=rows,
         scope="One real rendered mounted RGB-D frame from the first fully screened station, no replacing invisible targets."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","capture"))
    for n in ("prior","v25","v30","views","map","root","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=n=="output")
    a=p.parse_args()
    if a.action=="freeze" and all((a.prior,a.v25,a.v30,a.views,a.map)):
        freeze(a.prior,a.v25,a.v30,a.views,a.map,a.output)
    elif a.action=="capture" and a.root:
        capture(a.root,a.output)
    else:
        p.error("Specify the disjoint registration and output")


if __name__=="__main__":
    main()
