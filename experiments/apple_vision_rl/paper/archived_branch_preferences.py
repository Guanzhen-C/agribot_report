"""Query exact archived parking geometry on multiple original training trees, offline only."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_dataset import sha256
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from ..orchard_overview_panorama import SCOPE
from . import continuous_orchard_live as live
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .native_branch_preferences import KINDS,examine


def enroll(a):
    manifest = a.data/"manifest.json"
    roster, labels = read(manifest)["rows"],read(a.labels)
    require_hashes(labels["inputs"])
    if Path(labels["source_manifest"])!=manifest:
        raise ValueError("The candidate bank is tied to a different camera manifest")
    with np.load(labels["arrays"],allow_pickle=False) as tensor:
        eligible = tensor["eligible"]
    holdout = {r["tree"] for r in roster if r["split"]!="train"}
    rows = defaultdict(list)
    for i,(r,ok) in enumerate(zip(roster,eligible,strict=True)):
        if ok and r["split"]=="train" and r["stage"] in KINDS:
            rows[r["tape"]].append(i)
    origin = [Path(r["proof"]) for r in read(a.provenance)["sources"] if r["scope"]=="physical_complete"]
    origin += [p for wave in a.wave for p in wave.glob("trials/*/verified_stow_to_tray.json")]
    cases, witnesses = [],{}
    for proof in sorted(set(origin)):
        report = read(proof)
        idx = rows.get(report["episode"],[]) if "episode" in report else []
        if (report.get("offset")!=[0.,0.,0.] or report.get("tree") in holdout or len(idx)<8):
            continue
        source = proof.parent
        plan = source/"physical_trial_plan.json"
        signed = read(plan)["inputs"]|report["signed"]
        old = source/"scene/world.sdf"
        if str(old) not in signed:
            continue
        require_hashes(signed)
        grip = read(source/"physical_pick.json")["grip"]["sim_s"]
        after = [i for i in idx if grip-5.5<roster[i]["time_ns"]/1.e9<grip-.4]
        if len(after)<6:
            continue
        after = [after[i] for i in np.unique(np.linspace(0,len(after)-1,min(a.anchors,len(after)),dtype=int))]
        cases.append(dict(site=report["site"],tree=report["tree"],proof=str(proof),rows=after,
                          panorama=roster[after[0]]["scope"]==SCOPE))
        witnesses |= fingerprints([proof,plan,old,source/"physical_pick.json"])
    selected = {}
    for row in sorted(cases,key=lambda c:(not c["panorama"],-len(c["rows"]),c["tree"])):
        selected.setdefault(row["tree"],row)
    selected = list(selected.values())[:a.count]
    if len(selected)<5:
        raise ValueError(f"Not enough fully documented original training trees ({len(selected)})")
    pins = witnesses|fingerprints([manifest,a.labels,a.bench,a.fixed_plugin,a.provenance,Path(__file__),
                                  Path(examine.__code__.co_filename)])
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(cases=selected,inputs=pins,data=str(a.data),labels=str(a.labels),bench=str(a.bench),
         fixture=str(a.fixed_plugin),scope="Training only: registered exact original base geometry, no alternative actions are executed."))
    print(json.dumps(dict(sites=[r["site"] for r in selected])),flush=True)


def archive_fruit(world):
    expected = {}
    for model in ET.parse(world).getroot().findall("world/model"):
        name = model.attrib["name"]
        if name.startswith("harvest_apple_"):
            p = np.fromstring(model.findtext("pose",""),sep=" ")
            link = np.fromstring(model.findtext("link[@name='fruit']/pose","0 0 0 0 0 0"),sep=" ")
            if p.shape!=(6,) or link.shape!=(6,) or np.any(link):
                raise ValueError("Unexpected frame on archived native fruit collision model")
            expected[name] = p
    return expected


def measure(a,case):
    import full_local as engine
    import rclpy

    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Archive collision checks are isolated software only")
    protocol = read(a.output/"protocol.json")
    require_hashes(protocol["inputs"])
    proof = Path(case["proof"])
    truth = read(proof)
    spec = live.witnessed_reference(Path(truth["reference"]),Path(protocol["bench"]))
    if spec["site"]!=case["site"] or not np.allclose(truth["park"],spec["park"],rtol=0.,atol=1.e-6):
        raise ValueError("Archive stop identity changed")
    archive = proof.parent/"scene"
    archived = archive_fruit(archive/"world.sdf")
    original_pose = np.asarray(read(proof.parent/"physical_pick.json")["base_in_world"])
    if (original_pose.shape!=(7,) or not np.isfinite(original_pose).all()
            or math.dist(original_pose[:2],spec["park"][:2])>.06):
        raise ValueError("The witnessed archived base is not at its signed stop")
    root = a.output/case["site"]
    root.mkdir(exist_ok=False)
    scene = root/"scene"
    engine.prepare(spec["source"],scene,True,park_pose=spec["park"],whole_task=True,
                   wood_cache=spec["wood"],paper_sites=[spec["site"]])
    env = "rdk/arm_environment.json"
    if sha256(scene/env)!=sha256(archive/env) or sha256(scene/"vehicle.urdf")!=sha256(archive/"vehicle.urdf"):
        raise ValueError("Native orchard collision mesh or vehicle URDF changed")
    fruits = archive_fruit(scene/"world.sdf")
    if set(fruits)!=set(archived) or any(not np.array_equal(fruits[k],archived[k]) for k in fruits):
        raise ValueError("A different set of original fruit obstacles cannot label the archival images")
    if not fruits:
        raise ValueError("No original fruit obstacles in the archival reconstruction")
    live.mount_physics(scene,spec["physics"],root/"stem_trace.jsonl",spec["grip_stiffness"])
    live.add_fixed_parking(scene/"world.sdf",Path(protocol["fixture"]))
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    urdf = scene/"vehicle.urdf"
    native,bounds = NativeChunk(urdf),live.limits(urdf)
    data = Path(protocol["data"])
    rows = read(data/"manifest.json")["rows"]
    src = index_frames(Path(truth["episode"])/"samples.jsonl")
    labels = read(Path(protocol["labels"]))
    with np.load(data/"actions.npz",allow_pickle=False) as arr,np.load(labels["arrays"],allow_pickle=False) as lab:
        states,teach = arr["state"],lab["labels"]
    output = root/"branch_candidates.jsonl"
    base_receipt = root/"registered_geometry.json"
    pairs,positive = 0,0
    with ExitStack() as stack,output.open("x",buffering=1) as stream:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        live.bringup(engine,stack,scene,root)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = live.observed_arm(engine)(scene/"rdk",root)
        stack.callback(arm.destroy_node)
        arm.parking_fixture(True)
        current = arm.wait_observation()
        live_fruits = {p["model"]:p for p in current["fruits"]}
        if any(k not in live_fruits or math.dist(p[:3],live_fruits[k]["socket_in_world"])>.004 or
               (Rotation.from_euler("xyz",p[3:]).inv()*Rotation.from_quat(live_fruits[k]["orientation_in_world"])).magnitude()>.06
               for k,p in archived.items()):
            raise ValueError("Native observed obstacles do not match signed stem positions")
        scenes = current|dict(base_in_world=original_pose.tolist(),
            fruits=[live_fruits[k]|dict(socket_in_world=p[:3].tolist(),
                    orientation_in_world=Rotation.from_euler("xyz",p[3:]).as_quat().tolist()) for k,p in archived.items()])
        arm.environment(scenes)
        save(base_receipt,dict(archive_pose=original_pose.tolist(),cold_sim_pose=current["base_in_world"],
             environment_sha256=sha256(scene/env),verified_world_sha256=sha256(archive/"world.sdf"),
             scope="Geometry used only for an offline check; the original pose is never a model input."))
        for i in case["rows"]:
            angles = np.asarray(src[rows[i]["time_ns"]]["measured_joints"],dtype=np.float64)
            if (not np.allclose(angles[:6],states[i,8:],rtol=0.,atol=1.e-7)
                    or abs(angles[6:].sum()-states[i,7])>1.e-7):
                raise ValueError("Panorama and actual recorded joint feedback disagree")
            good = examine(native,arm,bounds,states[i],angles,teach[i])
            if good["segments"]!=4:
                continue
            positive += 1
            bad = []
            for magnitude in (.55,.85):
                for joint in (0,1,2,4,3,5):
                    for sign in (-1.,1.):
                        delta = teach[i].copy()
                        delta[:4,joint] = np.clip(delta[:4,joint]+sign*magnitude,-1.,1.)
                        answer = examine(native,arm,bounds,states[i],angles,delta)
                        if (answer["segments"]<4 and answer["error"]=="A retimed setpoint intersects the native collision scene"
                                and any("orchard_branches" in p for p in answer["reported_objects"])):
                            bad.append(answer)
                    if len(bad)>=4:
                        break
                if len(bad)>=4:
                    break
            pairs += len(bad)
            stream.write(json.dumps(dict(row=i,positive=good,branch_rejections=bad))+"\n")
    save(root/"evidence.json",dict(site=case["site"],tree=case["tree"],checked=len(case["rows"]),
         positive=positive,branch_pairs=pairs,scope="Planning-checked alternatives; never sent to an actuator.",
         inputs=fingerprints([a.output/"protocol.json",proof,base_receipt,output,scene/env,scene/"world.sdf",Path(__file__)])))
    print(json.dumps(dict(site=case["site"],positive=positive,branch_pairs=pairs)),flush=True)


def campaign(a):
    proto = read(a.output/"protocol.json")
    for case in proto["cases"]:
        path = a.output/(case["site"]+".log")
        with path.open("x") as log:
            launched = subprocess.run([sys.executable,"-u","-m",__spec__.name,"worker","--output",str(a.output),
                                      "--site",case["site"]],stdout=log,stderr=subprocess.STDOUT,check=False)
        proof = a.output/case["site"]/"evidence.json"
        print(json.dumps(dict(site=case["site"],exit=launched.returncode,
                  pairs=read(proof)["branch_pairs"] if proof.is_file() else None)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("enroll","run","worker"))
    for key in ("data","labels","bench","fixed-plugin","output","provenance"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="output")
    p.add_argument("--wave",action="append",type=lambda s:Path(s).resolve(),default=[])
    p.add_argument("--count",type=int,default=10)
    p.add_argument("--anchors",type=int,default=14)
    p.add_argument("--site")
    a = p.parse_args()
    if a.command=="enroll":
        enroll(a)
    elif a.command=="worker":
        case, = (c for c in read(a.output/"protocol.json")["cases"] if c["site"]==a.site)
        measure(a,case)
    else:
        campaign(a)
