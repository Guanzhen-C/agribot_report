"""Register future mobile attempts without reading measured closure outcomes."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import SCREEN_SCHEMA, fingerprints, require_hashes
from .catalog import file_hash, projection
from .joint_stations import LEG_M, WOOD_BAND, displacement, footprint_rectangle, read, save
from .mobile_map import Grid


def measured_xyz_yaw(base):
    yaw = float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])
    return [*base[:2],yaw]


def run(args):
    cat, geometry, screen = (read(p) for p in (args.catalogue,args.map_protocol,args.screen))
    require_hashes(cat["fingerprints"])
    screen_path = Path(screen["protocol"])
    plan = read(screen_path)
    if (screen["schema"]!=SCREEN_SCHEMA or file_hash(screen_path)!=screen["protocol_sha256"] or
            file_hash(args.catalogue)!=plan["catalogue_sha256"]):
        raise ValueError("Geometry screen and native catalogue must match")
    require_hashes(plan["inputs"])
    adaptation = args.adaptation_plan
    model_ledger = read(adaptation)
    fit_summary = adaptation.parent/"summary.json"
    summary = read(fit_summary)
    if (summary["plan_sha256"]!=file_hash(adaptation) or
            summary["models"][args.adapter.parent.name]["sha256"]!=file_hash(args.adapter)):
        raise ValueError("The base VLA weights must match the registered adaptation plan")
    sites = {r["site"]:r for r in cat["sites"]}
    seen_trees = {r["tree"] for split in ("old_train","train","calibration","source_selection","live","outcomes")
                  for r in model_ledger[split]}
    for name in model_ledger["old_cal"]:
        with np.load(name,allow_pickle=False) as file:
            site = file["selected_site" if "selected_site" in file.files else "selected"].item()
            seen_trees.add(sites[site]["tree"])
    trees = sorted({r["tree"] for r in screen["records"]})
    if seen_trees & set(trees):
        raise ValueError("The proposed mobile station overlaps the base VLA adaptation ledger")
    original = Grid.read(Path(geometry["full_map"]))
    require_hashes({str(original.path):geometry["map_yaml_sha256"],str(original.image_path):geometry["map_image_sha256"]})
    wood = read(Path(cat["wood_cache"]))
    grid = replace(original,pixels=original.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)[0])
    hull = footprint_rectangle(geometry["footprint"],geometry["padding_m"],LEG_M,LEG_M)
    entries = []
    for row in screen["records"]:
        if "passed" not in row["plan"]:
            continue
        park = row["park"]
        route = grid.covers_footprint(park,hull)
        settled = [row["base"],*(p["pose"] for p in row["robust"] if "pose" in p)]
        uv = [projection(sites[row["site"]],measured_xyz_yaw(b),b[2]) for b in settled]
        status = ("no_swept_corridor" if not route else "native_view_unverified" if any(p is None for p in uv)
                  else "eligible_for_live_test")
        entries.append(dict(tree=row["tree"],site=row["site"],screen_pose_index=row["index"],status=status,
             perturbed_plans=row["passes"],projected_uv=uv,park=park,start=displacement(park,-LEG_M),
             exit=displacement(park,LEG_M),projection_center_error_px=(math.dist(uv[0],(320.,240.)) if uv[0] else None)))
    selected = []
    for tree in trees:
        possible = [r for r in entries if r["tree"]==tree and r["status"]=="eligible_for_live_test"]
        if possible:
            selected.append(min(possible,key=lambda p:(-p["perturbed_plans"],p["projection_center_error_px"],p["screen_pose_index"])))
    if args.output.exists():
        raise ValueError("Do not overwrite a future evaluation roster")
    save(args.output,dict(registered_trees=trees,prior_adapter_trees=sorted(seen_trees),selected=selected,entries=entries,
        inputs=fingerprints((Path(__file__),args.screen,screen_path,args.catalogue,args.map_protocol,args.adapter,
                             adaptation,fit_summary,original.path,original.image_path,Path(cat["wood_cache"]))),
        note="No contact outcomes consulted. Approximate native camera projection and swept map only; no live test completed."))
    print(json.dumps(dict(registered=trees,eligible=[r["tree"] for r in selected],status_counts={s:sum(r["status"]==s for r in entries)
                       for s in sorted({r["status"] for r in entries})})),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalogue","map-protocol","screen","adapter","adaptation-plan","output"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
