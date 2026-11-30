"""Measure extra swept-footprint padding on the original discrete orchard routes."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment


LEVELS_MM=(0,10,20,30,40,60)


def padding_reserve(grid,path,footprint,padding):
    if not math.isfinite(padding) or padding<0. or len(path)<2:
        raise ValueError("Expected a registered moving leg and valid original padding")
    clear=None
    for mm in LEVELS_MM:
        hull=footprint_rectangle(footprint,padding+mm*.001)
        pose=blocked_segment(grid,path,hull)
        if pose is not None:
            return dict(last_clear_mm=clear,first_blocked_mm=mm,first_blocked_pose=pose)
        clear=mm
    return dict(last_clear_mm=clear,first_blocked_mm=None,first_blocked_pose=None)


def planar_residual_bounds(pose_residuals,hull):
    radius=max(math.hypot(x,y) for x,y in hull)
    return [math.hypot(v[0],v[1])+2*radius*math.sin(abs(v[5])/2) for v in pose_residuals]


def screen(paths,out):
    files=fingerprints([Path(__file__),*paths,Path(__file__).with_name("mobile_map.py"),
                        Path(__file__).with_name("joint_stations.py")])
    geometries=[]
    registered=Counter()
    for path in paths:
        d=read(path)
        require_hashes(d["inputs"])
        files |= d["inputs"]
        if not d["scope"].startswith("Held-out synthetic"):
            raise ValueError("Only use the unmodified separate-layout roster")
        footprint,pad=d["footprint"],d["padding_m"]
        upper=planar_residual_bounds([r["value"] for r in d["residuals"]],footprint_rectangle(footprint,pad))
        group=path.parents[1].name
        seen=set()
        for row in d["rows"]:
            for tag,station in row["parks"].items():
                if tag in seen:
                    raise ValueError("A registered park cannot appear twice")
                seen.add(tag)
                grid=Grid.read(Path(station["route_map"]))
                files |= fingerprints([grid.path,grid.image_path])
                legs={name:padding_reserve(grid,station[name]["selected"]["path"],footprint,pad)
                      for name in ("ingress","egress")}
                passed=min(-1 if leg["last_clear_mm"] is None else leg["last_clear_mm"] for leg in legs.values())
                geometries.append(dict(layout=group,tree=row["tree"],site=row["site"],park=tag,
                    modes=[k for k,tags in row["selected"].items() if tag in tags],
                    original_padding_m=pad,development_residual_example_mm=1000*max(upper),legs=legs,
                    both_legs_clear_mm=passed,route_map=str(grid.path)))
        registered[group]+=len(seen)
    counts={layout:{mm:sum(r["layout"]==layout and r["both_legs_clear_mm"]>=mm for r in geometries)
                    for mm in LEVELS_MM} for layout in registered}
    save(out,dict(inputs=files,rows=geometries,registered=registered,counts_both_legs=counts,probe_levels_mm=LEVELS_MM,
         scope="Probe increasing extra padding on the frozen raster at the original swept samples until blocked. "
         "This is a discrete availability sensitivity, not a measured driving or continuous safety certificate. "
         "The upper development example bounds rigid planar footprint displacement for those measured parked "
         "residuals only; it is not a distribution of mid-route tracking errors."))
    print(json.dumps(dict(registered=registered,counts=counts)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nominations",required=True,nargs="+",type=lambda s:Path(s).resolve())
    p.add_argument("--output",required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    screen(a.nominations,a.output)
