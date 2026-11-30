"""Screen poses for held-out original apples without changing orchard visuals."""

import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment


SCHEMA = "native-orchard-original-fruit-view-survey-v156"
FRUIT = "harvest_apple_"
PARKED_X = (-.42, -.28, -.14, 0., .14, .28, .42)
PARKED_Y = (-.04, 0., .10, .20)
RADIUS_M = .032
MIN_SUPPORT = 16
MIN_GAP_PX = 25
SURFACE_TOLERANCE_M = .03


def labeled_targets(adapter):
    """Read both the whole-task demonstrations and its wrist-init data manifest."""
    card_path = adapter.parent / "adaptation.json"
    card = read(card_path)
    wrist = native.REPO / card["wrist_init"]
    wrist_card = wrist.parent / "adaptation.json"
    records, paths = [], [adapter, card_path, wrist, wrist_card]
    wrist_data = read(wrist_card)
    for key, group in (("task_train",card["train"]),("task_select",card["holdout"]),
                       ("wrist_train",wrist_data["train_data"]),("wrist_select",[wrist_data["holdout_data"]])):
        for spec in group:
            path = (native.REPO / spec).resolve()
            if key.startswith("task_"):
                with np.load(path,allow_pickle=False) as sample:
                    fruit = str(sample["selected"].item())
            elif (path.parent / "result.json").is_file():
                capture = path.parent / "result.json"
                fruit = read(capture)["fruit"]
                paths.append(capture)
            else:
                capture = path.parents[1] / "harvest.json"
                fruit, = {r["model"] for r in read(capture)["candidates"]}
                if path.parent.name != fruit:
                    raise ValueError(f"The archived crop name does not match its source target: {path}")
                paths.append(capture)
            if not fruit.startswith(FRUIT):
                raise ValueError(f"No original fruit identity in {path}")
            records.append(dict(stage=key, fruit=fruit, source=str(path)))
            paths.append(path)
    return records, fingerprints(paths)


def fruit_poses(world):
    out = {}
    for model in world.findall("model"):
        ident = model.get("name", "")
        if not ident.startswith(FRUIT):
            continue
        p = model.find("pose")
        link = model.find("link[@name='fruit']")
        if p.attrib or link is None or link.find("pose") is not None:
            raise ValueError(f"Unsupported geometry binding at {ident}")
        x = list(map(float,p.text.split()))
        out[ident] = dict(socket=x[:3], rpy=x[3:])
    return out


def image_support(frame, fruit_positions, camera_pose, fov):
    rgb, depth, base = (frame[k] for k in ("rgb", "depth_m", "camera_in_world"))
    rows, cols = depth.shape
    rb = Rotation.from_quat(base[3:]).inv()
    rc = Rotation.from_euler("xyz",camera_pose[3:]).inv()
    focal = (cols/2.)/math.tan(fov/2.)
    results = {}
    for model, pose in fruit_positions.items():
        up = Rotation.from_euler("xyz",pose["rpy"]).apply([0,0,1])
        center = np.subtract(pose["socket"],RADIUS_M*up)
        x,y,z = rc.apply(rb.apply(center-base[:3])-camera_pose[:3])
        if not x > RADIUS_M:
            continue
        u,v = round(cols/2.-focal*y/x), round(rows/2.-focal*z/x)
        if not 12 <= u < cols-12 or not 12 <= v < rows-12:
            continue
        region = np.s_[v-12:v+12,u-12:u+12]
        r,g,b = rgb[region].astype(float).transpose(2,0,1)
        red = (r>=9) & (r>=1.7*g+3) & (r>=1.3*b+3)
        d = depth[region]
        surface = x-RADIUS_M
        near = np.isfinite(d) & (np.abs(d-surface) <= SURFACE_TOLERANCE_M)
        results[model] = dict(u=int(u),v=int(v),red_pixels=int(red.sum()),joint_support=int((red & near).sum()),
                              expected_surface_m=float(surface))
    return results


def paired_order(view, target, context):
    a,b = view.get(target), view.get(context)
    if a is None or b is None or min(a["joint_support"],b["joint_support"]) < MIN_SUPPORT:
        return None
    if abs(a["u"]-b["u"]) < MIN_GAP_PX:
        return None
    return "left" if a["u"] < b["u"] else "right"


def rank(poses, targets, existing, original):
    choices = []
    for row in poses:
        if row["state"] != "captured":
            continue
        first, repeat = (f["support"] for f in row["conditions"])
        for model in targets:
            for partner in existing:
                if model == partner:
                    continue
                side = paired_order(first,model,partner)
                if side is None or side != paired_order(repeat,model,partner):
                    continue
                strength = min(v[m]["joint_support"] for v,m in product((first,repeat),(model,partner)))
                choices.append(dict(park=row["park"], id=row["id"], target=model, context=partner,
                     side=side, weakest_support=strength, changed_stop_m=math.dist(row["park"][:2],original[:2])))
    return sorted(choices,key=lambda r: (r["changed_stop_m"],-r["weakest_support"],r["target"],r["context"],r["id"]))


def check_visual_clone(source_scene, rendered):
    def appearance(node):
        return node.tag,tuple(sorted(node.attrib.items())),(node.text or "").strip(),tuple(
            appearance(s) for s in node if s.tag not in ("plugin","static"))
    from .survey import MODEL

    baseline = [appearance(el) for el in source_scene if el.tag in ("model","include")]
    new = [appearance(el) for el in rendered if el.tag in ("model","include") and el.get("name") != MODEL]
    if baseline != new:
        raise ValueError("The optical cart may not replace any existing scene or fruit visual")


def scan(reference, out):
    import rclpy
    from simulate import gazebo
    from task_vla_wire import OVERVIEW_FOV, OVERVIEW_POSE
    from . import body_capture, survey
    from .collect import simulation_slot

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("95","1"):
        raise RuntimeError("View screen only accepts private loopback domain 95")
    prior, authority = (reference/n for n in ("verified_original_orchard.json","original_assets.json"))
    proof, receipt = read(prior), read(authority)
    source, adapter = (Path(receipt[k]) for k in ("source","adapter"))
    m, w = native.source_manifest(source)
    trace = reference / "trial/nav_truth.jsonl"
    require_hashes({str(k):proof["inputs"][str(k)] for k in (trace,authority)})
    require_hashes(receipt["inputs"])
    if not proof["passed"] or proof["schema"] != native.SCHEMA:
        raise ValueError("Obtain a complete original route before reusing its actual parking offset")
    stem = native.event(read(reference / "trial/harvest.json")["events"],"task_policy_step",step=0)
    with trace.open() as stream:
        measured = min(map(json.loads,stream),key=lambda r:abs(r["sim_time_sec"]-stem["overview_stamp_ns"]*1e-9))
    if measured["permitted"] or abs(measured["sim_time_sec"]-stem["overview_stamp_ns"]*1e-9) > .12:
        raise ValueError("Use a genuinely stopped witnessed survey offset")
    x,y,z,*q = measured["pose"]
    angles = Rotation.from_quat(q).as_euler("xyz").tolist()
    dx,dy,da = x-m["park"][0],y-m["park"][1],math.remainder(angles[2]-m["park"][2],math.tau)
    observed_delta = [dx,dy,da]
    source_shapes = fruit_poses(w)
    demo, supporting = labeled_targets(adapter)
    trained = {d["fruit"] for d in demo}
    if not trained <= source_shapes.keys():
        raise ValueError("Expected original orchard demonstration targets")
    targets = sorted(source_shapes.keys()-trained)
    grid = Grid.read(source / "rdk/map.yaml")
    conf = yaml.safe_load((source / "rdk/nav2.yaml").read_text())
    costmap = conf["local_costmap"]["local_costmap"]["ros__parameters"]
    footprint = yaml.safe_load(costmap["footprint"])
    if costmap["footprint_padding"] != 0. or not footprint:
        raise ValueError("Use the unchanged native controller footprint")
    alternate = min(position["socket"][0] for position in source_shapes.values())+.46
    positions = sorted({(round(center+u,3),round(m["park"][1]+v,3),m["park"][2])
                        for center,u,v in product((alternate,m["park"][0]),PARKED_X,PARKED_Y)})
    lock = receipt["inputs"] | supporting | fingerprints([prior,authority,trace,Path(__file__),
           reference/"trial/harvest.json",Path(body_capture.__file__),Path(survey.__file__)])
    out.mkdir(exist_ok=False,parents=True)
    spec = out / "protocol.json"
    save(spec,dict(schema=SCHEMA, source=str(source), adapter=str(adapter), inputs=lock, targets=targets,
         observed_delta=observed_delta, pose_roster=positions, identity_training=demo, source_park=m["park"],
         camera=list(OVERVIEW_POSE), map=str(grid.path), policy="min joint chroma/depth support at both fixed poses; "
         "min change in native park first, look up a real in-scene fruit; no test losses or grasp votes select stop"))
    det = out / "world.sdf"
    results, raw = [], {}
    with (simulation_slot(), patch.object(body_capture,"PAPER_OVERVIEW_POSE",OVERVIEW_POSE),
          patch.object(body_capture,"WIDTH",640),patch.object(body_capture,"HEIGHT",480),
          patch.object(survey,"WIDTH",640),patch.object(survey,"HEIGHT",480)):
        body_capture.render_scene(source,det,True)
        check_visual_clone(w,native.world(det))
        rclpy.init()
        probe = survey.Probe()
        try:
            with gazebo(out,out/"gazebo.log"):
                probe.wait_for_simulator()
                for i,park in enumerate(positions):
                    row = dict(park=park,id=f"p{i:02d}")
                    a,b,theta = park
                    perturbed = (a+dx,b+dy,theta+da)
                    if (blocked_segment(grid,[m["outbound_via"][-2],park],footprint) is not None or
                            not grid.covers_footprint(perturbed,footprint)):
                        results.append(row|dict(state="map_veto"))
                        continue
                    actual = []
                    try:
                        for mode,sub in (("nominal",park),("witness_offset",perturbed)):
                            q0 = Rotation.from_euler("xyz",[angles[0],angles[1],sub[2]]).as_quat()
                            frame = probe.take([*sub[:2],z],q0)
                            path = out / f"{row['id']}_{mode}.npz"
                            np.savez_compressed(path,**frame)
                            raw |= fingerprints([path])
                            actual.append(dict(mode=mode, frame=str(path), base=frame["camera_in_world"],
                                                support=image_support(frame,source_shapes,OVERVIEW_POSE,OVERVIEW_FOV)))
                    except TimeoutError as error:
                        results.append(row|dict(state="camera_veto",conditions=actual,error=str(error)))
                    else:
                        results.append(row|dict(state="captured", conditions=actual))
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
            ranked = rank(results,targets,sorted(trained),m["park"])
            save(out/"verified_view_survey.json",dict(schema=SCHEMA,inputs=lock|raw|fingerprints([spec,det]),
                 scope="Original parked optics only. The stowed vehicle is a rendering proxy. No physical arrival or "
                       "arm/fruit motion. Map screen cannot certify Smac plan or MoveIt reach.",
                 original_models=len(native.originals(w)), rows=results, ranked=ranked, all=len(positions),
                 captured=sum(r["state"]=="captured" for r in results),qualified=len({r["id"] for r in ranked})))
    print(json.dumps(dict(candidates=len(positions),qualified=len({r["id"] for r in ranked}), first=ranked[:6])),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reference","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    scan(a.reference,a.output)
