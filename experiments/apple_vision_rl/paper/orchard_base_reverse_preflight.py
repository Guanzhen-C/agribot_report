"""Compare forward-only and reversible native Smac paths without starting any drive."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment
from .orchard_smac_preflight import planner


DOMAIN = "99"
SCHEMA = "original-orchard-reversible-native-smac-preflight-v1"
CASES = {
    "straight_ahead": [[16.,36.,0.], [[18.,36.,0.]]],
    "straight_behind": [[16.,36.,0.], [[14.,36.,0.]]],
    "forward_then_backward": [[16.,36.,0.], [[18.,36.,0.], [16.6,36.,0.]]],
    "backward_offset": [[22.,36.,0.], [[19.9,36.18,.04]]],
}


def motion(path):
    distance = {"forward":0., "reverse":0.}
    runs = []
    for a,b in zip(path,path[1:]):
        length = math.dist(a[:2],b[:2])
        if length<1.e-4:
            continue
        mean = a[2] + .5*math.remainder(b[2]-a[2],math.tau)
        signed = (b[0]-a[0])*math.cos(mean)+(b[1]-a[1])*math.sin(mean)
        if abs(signed)<.3*length:
            continue
        direction = "forward" if signed>0. else "reverse"
        distance[direction] += length
        if not runs or runs[-1]["direction"]!=direction:
            runs.append(dict(direction=direction,distance_m=length,from_pose=a,to_pose=b))
        else:
            runs[-1]["distance_m"] += length
            runs[-1]["to_pose"] = b
    return dict(forward_m=distance["forward"],reverse_m=distance["reverse"],
                runs=[r for r in runs if r["distance_m"]>=.075])


def compare(route, out):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=(DOMAIN,"1"):
        raise ValueError("This comparison is planner-only on a dedicated loopback domain")
    fixed = read(route)
    require_hashes(fixed["inputs"])
    nav_path = Path(fixed["source"])/"rdk/nav2.yaml"
    grid = Grid.read(Path(fixed["map"]))
    nav = yaml.safe_load(nav_path.read_text())
    cfg = nav["planner_server"]["ros__parameters"]["GridBased"]
    if cfg["motion_model_for_search"]!="DUBIN":
        raise ValueError("Use the original forward-only orchard Nav2 config as the control")
    global_ = nav["global_costmap"]["global_costmap"]["ros__parameters"]
    footprint = json.loads(global_["footprint"])
    if not all(grid.covers_footprint(p,footprint) for start,goals in CASES.values() for p in [start,*goals]):
        raise ValueError("A registered stationary start or goal crosses occupied orchard cells")
    for sub in (nav["planner_server"]["ros__parameters"],nav["map_server"]["ros__parameters"],global_):
        sub["use_sim_time"] = False
    out.mkdir(parents=True,exist_ok=False)
    pins = fixed["inputs"] | fingerprints([Path(__file__),route,nav_path,grid.path,grid.image_path])
    results = {}
    for model in ("DUBIN","REEDS_SHEPP"):
        folder = out/model.lower()
        folder.mkdir()
        config = folder/"nav2_planner.yaml"
        cfg["motion_model_for_search"] = model
        with config.open("x") as stream:
            yaml.safe_dump(nav,stream)
        pins |= fingerprints([config])
        rows = {}
        with contextmanager(planner)(grid,config,CASES["straight_ahead"][0],folder) as ask:
            for key,(start,goals) in CASES.items():
                planned,status,seconds = ask(start,goals)
                details = motion(planned)
                end_error = math.dist(planned[-1][:2],goals[-1][:2]) if planned else None
                blocked = blocked_segment(grid,planned,footprint) if len(planned)>1 else None
                rows[key] = dict(status=status,wall_s=seconds,end_error_m=end_error,blocked=blocked,
                                 clear=bool(planned and blocked is None and end_error<=.18),path=planned,**details)
                print(json.dumps(dict(model=model,case=key,status=status,reverse_m=details["reverse_m"],
                                      forward_m=details["forward_m"],collision_free=rows[key]["clear"])),flush=True)
        results[model] = rows
    pattern = lambda row:[r["direction"] for r in row["runs"]]
    main = results["REEDS_SHEPP"]
    qualified = (all(value["clear"] for value in main.values()) and pattern(main["straight_ahead"])==["forward"]
        and pattern(main["straight_behind"])==["reverse"] and main["straight_behind"]["reverse_m"]>=1.65
        and pattern(main["forward_then_backward"])==["forward","reverse"] and main["backward_offset"]["reverse_m"]>1.)
    verify = fingerprints([Path(planner.__code__.co_filename)])
    require_hashes(pins|verify)
    save(out/"comparison.json",dict(schema=SCHEMA,inputs=pins|verify,results=results,qualified=qualified,
        scope="Planner-only with the original map and footprint. Does not verify signed MPPI or wheel feedback."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    p.add_argument("--fixed",type=path,required=True)
    p.add_argument("--output",type=path,required=True)
    a = p.parse_args()
    compare(a.fixed,a.output)
