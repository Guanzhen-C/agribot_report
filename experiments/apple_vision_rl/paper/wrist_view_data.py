"""Freeze and render camera-only wrist actions from native mounted RGB-D prompts."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA, TCP, WRIST_FOV, wrist_orientation_in_shell
from simulate import gazebo
from .active_views import observation_features
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER, RADIAL_APPLE_M, TargetDetector
from .joint_stations import read, save
from .survey import Probe, survey_scene
from .wrist_view_geometry import HYPOTHESES, depth_cue, gaze, qualified


SCHEMA = "actual-orchard-depth-wrist-probe-views-v1"


def front_prompt(rgb, depth, camera, fov, true_point):
    """Approximate a human click on a still visible fruit pixel; not a policy feature label."""
    f = 160./math.tan(fov/2.)
    optical = Rotation.from_quat(camera[3:]).inv().apply(true_point-camera[:3])
    if optical[0]<.07:
        return None
    u, v = 160.-(f/optical[0])*optical[1:]
    r = f*RADIAL_APPLE_M/optical[0]
    if not (6<=u<314 and 6<=v<234):
        return None
    values = []
    for y in range(max(6,round(v-.75*r)),min(234,round(v+.75*r)+1)):
        for x in range(max(6,round(u-.75*r)),min(314,round(u+.75*r)+1)):
            if (x-u)**2+(y-v)**2>(.75*r)**2:
                continue
            pix = rgb[y,x].astype(float)
            z = depth[y,x]
            if pix[0]>=8 and pix[0]>1.45*pix[1]+2 and pix[0]>1.25*pix[2]+2 and abs(z-optical[0]+.025)<.024:
                values.append((math.hypot(x-u,y-v),x,y))
    if not values:
        return None
    _,x,y = min(values)
    try:
        cue = depth_cue(depth.repeat(2,0).repeat(2,1),camera,fov,(2*x,2*y))
        gaze(cue,np.asarray(LITE6_SHOULDER),HYPOTHESES[0],0.)
    except ValueError:
        return None
    if math.dist(cue,true_point)>.045:
        return None
    return [2*x,2*y],cue


def freeze(previous, capture, output):
    old, archive = read(previous),read(capture/"summary.json")
    if archive["protocol_sha256"]!=file_hash(previous):
        raise ValueError("Use the exact previously recorded mounted-camera corpus")
    cat_path = Path(old["catalogue"])
    cat = read(cat_path)
    require_hashes(cat["fingerprints"])
    lookup = {(r["tree"],r["replica"],r["index"]):r for r in archive["records"]}
    cases, skipped = [], []
    for case in old["cases"]:
        if case["tree"]==234:
            continue  # The directly diagnosed pilot is not fitted or used as a held-out scoring tree.
        captures = []
        for index in (1,0,2,3,4):
            row = lookup.get((case["tree"],0,index))
            if row is None or "path" not in row:
                continue
            path = (capture/row["path"]).resolve()
            require_hashes({str(path):row["sha256"]})
            base = row["base"]
            center = Rotation.from_quat(base[3:]).inv().apply(np.asarray(case["expected_centers"][0])-base[:3])
            with np.load(path,allow_pickle=False) as f:
                point = front_prompt(f["rgb"],f["depth_m"],f["camera_in_base"],float(f["fov"]),center)
            if point is None:
                continue
            pixel,cue = point
            captures.append(dict(tree=case["tree"],split=case["fold"],site=case["sites"][0],base=base,
                pixel=pixel,cue=cue.tolist(),true_center_in_base=center.tolist(),observed_front=qualified(row["candidates"],cue) is not None,
                front_path=str(path),front_sha256=row["sha256"],front_candidates=row["candidates"]))
            break
        cases.extend(captures)
        if not captures:
            skipped.append(dict(tree=case["tree"],split=case["fold"],reason="No visible coherent annotated image patch"))
    inputs = fingerprints([Path(__file__),Path(__file__).with_name("wrist_view_geometry.py"),cat_path,previous,
                           capture/"summary.json",Path(old["detector"])/"fit.json"])
    output.mkdir(parents=True,exist_ok=False)
    save(output/"protocol.json",dict(schema=SCHEMA,inputs=inputs,catalogue=str(cat_path),detector=old["detector"],
         detector_fit_sha256=old["detector_fit_sha256"],actions=HYPOTHESES,cases=cases,skipped=skipped,
         scope="Actual orchard probe RGB-D. Tree identity reserved by prior split; no arm trajectory or gripper contact labels."))
    print(json.dumps(dict(cases=Counter(c["split"] for c in cases),front_miss=Counter(c["split"] for c in cases if not c["observed_front"]))),flush=True)


def capture(root):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("Use the isolated native probe renderer")
    path = root/"protocol.json"
    cfg = read(path)
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA or cfg["actions"]!=[list(a) for a in HYPOTHESES]:
        raise ValueError("Wrist view action library changed")
    cat = read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    frames = root/"frames"
    frames.mkdir(exist_ok=False)
    survey_scene(Path(cat["source"]),root/"world.sdf")
    detector = TargetDetector(Path(cfg["detector"]),"rgbd_counterfactual",cfg["detector_fit_sha256"])
    rows = []
    rclpy.init()
    probe = Probe()
    try:
        with gazebo(root,root/"gazebo.log") as (proc,_), (root/"camera_index.jsonl").open("x",buffering=1) as log:
            probe.wait_for_simulator()
            for case in cfg["cases"]:
                raw = Path(case["front_path"])
                require_hashes({str(raw):case["front_sha256"]})
                base = case["base"]
                rotation = Rotation.from_quat(base[3:])
                if proc.poll() is not None:
                    raise RuntimeError("Native Gazebo probe stopped")
                for i,pose in enumerate(HYPOTHESES):
                    info = dict(tree=case["tree"],action=i)
                    try:
                        tcp,attitude = gaze(case["cue"],np.asarray(LITE6_SHOULDER),pose,0.)
                        shell = Rotation.from_quat(attitude)
                        pos,rot = tcp+shell.apply(CAMERA-TCP),shell*wrist_orientation_in_shell()
                        frame = probe.take((rotation.apply(pos)+base[:3]).tolist(),(rotation*rot).as_quat().tolist())
                        measured = frame["camera_in_world"]
                        camera = [*rotation.inv().apply(np.asarray(measured[:3])-base[:3]),
                                  *(rotation.inv()*Rotation.from_quat(measured[3:])).as_quat()]
                        candidates,prob = detector.predict(frame["rgb"],frame["depth_m"],camera,WRIST_FOV,LITE6_SHOULDER)
                    except (ValueError,TimeoutError,RuntimeError) as error:
                        info["error"] = str(error)
                    else:
                        dest = frames/f"{case['tree']:03d}_{i:02d}.npz"
                        features = observation_features(frame["depth_m"],prob,candidates)
                        np.savez_compressed(dest,**frame,camera_in_base=camera,probability=prob,features=features)
                        info.update(camera=camera,candidate=qualified(candidates,case["cue"]),path=str(dest),sha256=file_hash(dest))
                    log.write(json.dumps(info,allow_nan=False)+"\n")
                    rows.append(info)
                print(json.dumps(dict(tree=case["tree"],total=len(rows),captured=sum("path" in r for r in rows))),flush=True)
    finally:
        probe.destroy_node()
        rclpy.try_shutdown()
    save(root/"summary.json",dict(protocol_sha256=file_hash(path),records=rows,detector=detector.provenance))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","capture"))
    for name in ("previous","archive","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="output")
    a = p.parse_args()
    if a.action=="freeze" and a.previous and a.archive:
        freeze(a.previous,a.archive,a.output)
    elif a.action=="capture":
        capture(a.output)
    else:
        p.error("Provide the paired archive and its registration")


if __name__=="__main__":
    main()
