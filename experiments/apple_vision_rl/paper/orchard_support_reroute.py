"""Register an alternative loaded exit for the same fruit and unchanged park."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_routes import arc, change, leg
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_support_departure import profile
from .terrain_replay import registered_mesh


SCHEMA = "orchard-new-verified-loaded-exit-v1"


def support_rank(profile):
    warp = [x["warp_bound_rad"] for x in profile]
    return max(warp),sum(warp)/len(warp)


def freeze(previous, root):
    pace = previous/"wheel_support.json"
    data = read(pace)
    require_hashes(data["inputs"])
    tree = data["tree"]
    slug = f"tree_{tree:03d}"
    original = Path(data["reference_run"])
    base = original.parent.parent
    source = base.parent.parent
    prior, cases = read(source/"comparison.json"),read(base/"trial.json")
    require_hashes(prior["inputs"]|cases["inputs"])
    case, = cases["trials"]
    old_guard_path = Path(case["guard"])
    old_guard = read(old_guard_path)
    old_screen_path, old_center_path = (Path(old_guard[x]) for x in ("screening","centering"))
    screen, center = read(old_screen_path),read(old_center_path)
    row, = screen["rows"]
    plan_path = Path(center["plan"])
    plan = read(plan_path)
    require_hashes(old_guard["inputs"]|screen["inputs"]|center["inputs"]|plan["inputs"])
    map_info = read(original/"mission.json")["manifest"]["mobile_research"]["map"]
    ground_path, mesh, wheels = registered_mesh(original/"scene/world.sdf")
    if ground_path!=Path(data["mesh"]):
        raise ValueError("Different world geometry from the signed ground diagnosis")
    raster_source = Grid.read(Path(map_info["source"]))
    require_hashes({str(raster_source.path):map_info["source_yaml_sha256"],
                    str(raster_source.image_path):map_info["source_image_sha256"]})
    cat = read(Path(cases["catalogue"]))
    require_hashes(cat["fingerprints"])
    wood_file = Path(cat["wood_cache"])
    wood = read(wood_file)
    global_pixels,_ = raster_source.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
    global_grid = replace(raster_source,pixels=global_pixels)
    park = row["park"]
    footprint = map_info["footprint"]
    hull = footprint_rectangle(footprint,screen["padding_m"])
    geometry = leg(global_grid,hull,park,screen["radius_m"],1,data["edge"]["arc_length_m"])
    root.mkdir(exist_ok=False,parents=True)
    (root/"crops").mkdir()
    reports = []
    accepted = []
    route_start = row["ingress"]["selected"]["path"][0]
    length = data["edge"]["arc_length_m"]
    count = math.ceil(length/geometry["maximum_sample_spacing_m"])
    inputs = fingerprints([Path(__file__),pace,source/"comparison.json",base/"trial.json",old_guard_path,
                           old_screen_path,old_center_path,plan_path,wood_file,raster_source.path,
                           raster_source.image_path,ground_path])
    for i,option in enumerate(geometry["options"]):
        k = option["curvature_m_inv"]
        receipt = dict(index=i,curvature=k,nominal_block=option["first_blocked_pose"])
        reports.append(receipt)
        if option["first_blocked_pose"] is not None or abs(k)<1e-8:
            continue
        course = [arc(park,k,length*j/count) for j in range(count+1)]
        edge = dict(path=course,curvature_m_inv=k,arc_length_m=length)
        crop = raster_source.crop_route([route_start,park,course[-1]],root/"crops"/f"{i:02d}")
        updated = Grid.read(Path(crop["research_yaml"]))
        pixels,_ = updated.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
        pixels.save(updated.image_path)
        updated = replace(updated,pixels=pixels)
        blocks = [blocked_segment(updated,p,hull) for p in (row["ingress"]["selected"]["path"],course)]
        audit = fingerprints([updated.path,updated.image_path])
        inputs |= audit
        receipt.update(exact_blocks=blocks,map=audit,end=course[-1])
        if any(blocks):
            continue
        items = profile(mesh,wheels,edge)
        cost = support_rank(items)
        receipt["support_cost"] = list(cost)
        accepted.append(((*cost,abs(k),i),edge,receipt,items))
    if not accepted:
        raise RuntimeError("No new forward arc clears the original padded obstacle tests")
    _, edge, selected, items = min(accepted,key=lambda entry:entry[0])
    original_cost = support_rank(data["geometry"])
    if selected["support_cost"][0]>=original_cost[0]:
        raise RuntimeError("No safer nominal support geometry; do not try a worse arbitrary curve")
    p = root/"new_exit.json"
    save(p,dict(schema=SCHEMA,inputs=inputs,tree=tree,site=data["site"],rows=reports,selected=selected,
                old_goal=data["edge"]["path"][-1],old_support_cost=list(original_cost),support=items,
                scope="Post-diagnostic route change, not the same endpoint as the fixed-route pace controls. "
                      "Keep ingress, fruit and park; select the lowest supported warp in the exact cropped map. "
                      "No physical support or cargo completion claim until live verification."))
    bundle = root/"route"
    bundle.mkdir()
    routes = bundle/"routes.json"
    saved = inputs|fingerprints([p])
    save(routes,screen|dict(inputs=screen["inputs"]|saved,rows=[row|dict(egress=dict(selected=edge))]))
    plan_dst = bundle/"plan.json"
    tag, = plan["routes"]
    old = plan["routes"][tag]
    argv = list(old["argv"])
    change(argv,"exit",3,edge["path"][-1])
    save(plan_dst,plan|dict(inputs=plan["inputs"]|saved|fingerprints([routes]),
                           routes={tag:old|dict(argv=argv)}))
    cent_dst = bundle/"centering.json"
    save(cent_dst,center|dict(inputs=center["inputs"]|saved|fingerprints([routes,plan_dst]),plan=str(plan_dst)))
    new_guard = bundle/"guarded.json"
    save(new_guard,old_guard|dict(inputs=old_guard["inputs"]|saved|fingerprints([routes,plan_dst,cent_dst]),
                                  screening=str(routes),centering=str(cent_dst)))
    destination = root/slug/"learned"
    destination.mkdir(parents=True)
    comparison = root/"comparison.json"
    save(comparison,prior|dict(inputs=prior["inputs"]|saved|fingerprints([new_guard]),route_schema=SCHEMA,
         scope=read(p)["scope"]))
    cohort = destination/"cohort.json"
    save(cohort,read(base/"cohort.json"))
    save(destination/"trial.json",cases|dict(inputs=cases["inputs"]|saved|fingerprints([comparison,new_guard,cohort]),
          trials=[case|dict(guard=str(new_guard),guard_sha256=file_hash(new_guard))]))
    print(json.dumps(dict(eligible=len(accepted),selected=selected["index"],curvature=edge["curvature_m_inv"],
                          support_bound=selected["support_cost"][0],previous=original_cost[0],
                          goal=edge["path"][-1])),flush=True)


def batch(root):
    from . import orchard_source_clock_park

    cfg = read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    if cfg["route_schema"]!=SCHEMA:
        raise ValueError("Missing frozen alternative exit")
    case, = [r for r in cfg["rows"] if r["final_status"]=="scheduled"]
    tree = case["tree"]
    folder = root/f"tree_{tree:03d}"/"learned"/"runs"
    folder.mkdir()
    out = folder/f"tree_{tree:03d}_{WRIST_MODE}"
    av = [sys.executable,"-m",orchard_source_clock_park.__name__,"trial","--root",str(root),"--output",str(out)]
    with out.with_suffix(".log").open("x",buffering=1) as fp:
        ret = subprocess.run(av,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
    save(out.with_suffix(".exit.json"),dict(argv=av,tree=tree,mode=WRIST_MODE,code=ret))
    print(json.dumps(dict(code=ret,output=str(out))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--previous",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.action=="freeze" and a.previous:
        freeze(a.previous,a.root)
    elif a.action=="batch":
        batch(a.root)
    else:
        p.error("Supply the signed previous terrain study")


if __name__=="__main__":
    main()
