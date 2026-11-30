"""Collect real camera pairs at the same geometry-qualified grasp phase."""

import argparse
from collections import deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_mobile_reserved_parking as lock
from . import orchard_stationary_world_transfer as resting
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .collect import simulation_slot, verified_episode
from .grip_evidence import preceding_frames
from .joint_stations import read, save
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


SCHEMA = "fresh-synchronous-wrist-pairs-v87"
PHASES = {"pregrasp":"ADVANCE","at_stem":"CLOSE","contact":"DETACH"}
PAIR_WINDOW_NS = 65_000_000
RGB_DEPTH_NS = 25_000_000
OFFSETS = ((.002,-.008,.018),(-.002,.010,-.018),(.003,-.012,.025),(-.003,.009,-.025))


def freeze(teacher, reserved, plugin, root):
    plan_file, protocol = teacher/"fit/plan.json", teacher/"protocol.json"
    plan, data, blind = map(read,(plan_file,protocol,reserved))
    require_hashes(plan["inputs"])
    require_hashes(data["inputs"])
    excluded = {int(r["tree"]) for r in blind["rows"]}
    excluded.add(227)
    seen, rows, proof = set(), [], []
    learned = {r["tree"] for name in ("old_train","train") for r in plan[name]}
    eligible = {r["id"] for k in ("train","calibration") for r in plan[k]}
    for job in data["rows"]:
        tree, fold = job["tree"],job["split"]
        if not job["footprint_clear"] or tree in excluded or tree in seen:
            continue
        if fold in ("train","calibration"):
            if job["id"] not in eligible:
                continue
            candidate = teacher/"teacher/records"/(job["id"]+".json")
            row = read(candidate)
            if row["status"]!="accepted" or row["job"]!=job:
                raise ValueError("Fresh supervision must start at an earlier contact-verified teacher station")
            proof.append(candidate)
        elif fold!="test" or tree in learned:
            continue
        seen.add(tree)
        # Tune neither camera sign nor magnitude on the V86 diagnostic or on old test performance.
        hue = hashlib.sha256(f"paired-optics-v87:{tree}".encode()).digest()[0]
        rows.append(dict(id=job["id"],site=job["site"],tree=tree,split=fold,park=job["park"],
                         offset=OFFSETS[hue%len(OFFSETS)]))
    if len({r["tree"] for r in rows if r["split"]=="train"})<4:
        raise ValueError("Preserve at least four teacher training trees outside the reserved study")
    catalog = read(Path(data["catalogue"]))
    sig = plan["inputs"] | data["inputs"] | catalog["fingerprints"] | fingerprints(
        [protocol,plan_file,reserved,plugin,Path(__file__),Path(data["catalogue"]),
         Path(data["chain"]),*proof])
    require_hashes(sig)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",dict(schema=SCHEMA,inputs=sig,source=catalog["source"],catalogue=data["catalogue"],
         wood=catalog["wood_cache"],chain=data["chain"],plan=str(plan_file),jobs=rows,excluded=sorted(excluded),
         parking_plugin=str(plugin),scope="Native teacher, two fresh rendered wrist streams on the same physical arm. "
                "No user robot, no motion from the additional camera. Test trees never fit or select weights."))
    print(json.dumps(rows),flush=True)


def second_camera(world_file, calibration):
    if world_file.is_symlink():
        raise ValueError("Do not edit the source orchard")
    doc = ET.parse(world_file)
    link = doc.find("world/model[@name='hil_ackermann']/link[@name='manipulator_gripper_shell']")
    original = link.find("sensor[@name='apple_rl_wrist']")
    second = deepcopy(original)
    y,pitch,yaw = calibration
    if abs(y)>.004 or max(abs(pitch),abs(yaw))>.030:
        raise ValueError("Perturbation exceeds the prespecified virtual camera mount tolerance")
    values = np.asarray([float(v) for v in original.findtext("pose").split()])
    parent = Rotation.from_euler("xyz",values[3:])
    origin = values[:3]+parent.apply([0.,y,0.])
    rotate = parent*Rotation.from_euler("yz",[pitch,yaw])
    second.set("name","apple_rl_wrist_training_pair")
    second.find("pose").text = " ".join(map(str,[*origin,*rotate.as_euler("xyz")]))
    second.find("update_rate").text = "20"
    plugin = second.find("plugin")
    plugin.set("name","apple_rl_wrist_training_pair_camera")
    plugin.find("ros/camera_name").text = "wrist_training_pair"
    plugin.find("frame_name").text = "apple_rl_wrist_training_pair_optical"
    link.append(second)
    doc.write(world_file,encoding="utf-8")


def view_data(rgb,depth):
    if (rgb.encoding not in ("rgb8","bgr8") or depth.encoding!="32FC1" or
            (rgb.height,rgb.width)!=(480,640) or (depth.height,depth.width)!=(480,640)):
        raise ValueError("Unexpected original paired sensor representation")
    rows = np.frombuffer(rgb.data,np.uint8).reshape(rgb.height,rgb.step)
    image = rows[:,:rgb.width*3].reshape(480,640,3)
    if rgb.encoding=="bgr8":
        image = image[:,:,::-1]
    kind = ">f4" if depth.is_bigendian else "<f4"
    meters = np.frombuffer(depth.data,kind).reshape(480,depth.step//4)[:,:640]
    return image,meters


def pair_class(original):
    import rclpy
    from camera_sync import fresh_pair
    from full_local import nsec
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    class PairedTeacher(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if not self.recording or not self.paper_solo:
                raise RuntimeError("The second sensor is restricted to teacher data acquisition")
            arm = self.arm
            self.paired_rgb,self.paired_depth = deque(maxlen=10), deque(maxlen=10)
            self.subs = [
                arm.create_subscription(Image,"/apple_rl/wrist_training_pair/image_raw",
                  lambda m:self.paired_rgb.append((nsec(m.header.stamp),m)),qos_profile_sensor_data),
                arm.create_subscription(Image,"/apple_rl/wrist_training_pair/depth/image_raw",
                  lambda m:self.paired_depth.append((nsec(m.header.stamp),m)),qos_profile_sensor_data),
            ]

        def run(self,*args,**kwargs):
            try:
                (self.arm.output_dir/"camera_pairs").mkdir()
                return super().run(*args,**kwargs)
            finally:
                for sub in self.subs:
                    self.arm.destroy_subscription(sub)

        def observe(self,step,suffix="",after=None):
            result = super().observe(step,suffix,after)
            if self.phase not in PHASES or suffix:
                return result
            _,_,stamp,_,_,_ = result
            deadline = time.monotonic()+1.2
            alt = None
            while time.monotonic()<deadline:
                alt = fresh_pair(self.paired_rgb,self.paired_depth,stamp-PAIR_WINDOW_NS-1,max_skew=RGB_DEPTH_NS,
                                 match_depth=lambda t:abs(stamp-t)<=PAIR_WINDOW_NS)
                if alt is not None:
                    break
                rclpy.spin_once(self.arm,timeout_sec=.025)
            arm = self.arm
            if alt is None:
                arm.event("wrist_pair_unavailable",step=step,phase=self.phase,source_stamp_ns=stamp)
                return result
            color,depth,second_stamp = alt
            image,meters = view_data(color,depth)
            path = self.directory/"raw"/f"step_{step:02d}.npz"
            with np.load(path,allow_pickle=False) as source:
                jq, b, tcp = (source[s].tolist() for s in ("joint_positions","base_in_world","tcp_in_base"))
            now = arm.wait_observation()["base_in_world"]
            fk = arm.fk()
            ps, qt = fk.position,fk.orientation
            now_tcp = [ps.x,ps.y,ps.z,qt.x,qt.y,qt.z,qt.w]
            actual = [arm.joints[name] for name in arm.state().joint_state.name]
            d,r = pose_gap(compose(b,tcp),compose(now,now_tcp))
            if (d>.001 or r>.010 or max(abs(x-y) for x,y in zip(jq,actual,strict=True))>.0005):
                arm.event("wrist_pair_unavailable",step=step,phase=self.phase,source_stamp_ns=stamp,reason="pose changed")
                return result
            dst = arm.output_dir/"camera_pairs"/f"step_{step:02d}.npz"
            np.savez_compressed(dst,wrist_rgb=image,wrist_depth_m=meters,rgb_ns=nsec(color.header.stamp),
                                depth_ns=second_stamp,original_depth_ns=stamp,phase=self.phase,before_base=b,
                                after_base=now,before_tcp=tcp,after_tcp=now_tcp,before_joints=jq,after_joints=actual)
            arm.event("wrist_pair_recorded",phase=self.phase,step=step,source_stamp_ns=stamp,
                      alt_stamp_ns=second_stamp,tool_drift_m=d,rotation_rad=r)
            return result

    return PairedTeacher


def worker(root,job_id,out):
    import full_local
    from agribot_hil_apple.harvest import Harvester

    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if (cfg["schema"]!=SCHEMA or (os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1")):
        raise RuntimeError("Use private loopback Gazebo")
    job, = [r for r in cfg["jobs"] if r["id"]==job_id]
    original = resting.parked_scene(full_local.prepare,cfg["parking_plugin"])

    def scene(source,where,arm_only,*args):
        info=original(source,where,arm_only,*args)
        second_camera(where/"world.sdf",job["offset"])
        return info

    argv = [sys.argv[0],"--source",cfg["source"],"--output",str(out),"--record-vla-task",
            "--arm-only","--paper-target",job["site"],"--park-pose",*map(str,job["park"]),
            "--training-wood-cache",cfg["wood"],"--paper-chain-weights",cfg["chain"],
            "--paper-chain-budget","14","--paper-overview-first","--paper-ik-priority","--test-offset-mm","0"]
    with (patch.object(full_local,"prepare",scene),patch.object(full_local,"WholePick",pair_class(full_local.WholePick)),
          patch.object(Harvester,"parking_fixture",lock.fixed),patch.object(sys,"argv",argv)):
        full_local.main()


def record(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for job in cfg["jobs"]:
            out = root/job["id"]
            event = out.with_suffix(".json")
            if event.is_file():
                continue
            command = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--job",job["id"],
                       "--output",str(out)]
            log = out.with_suffix(".log")
            with log.open("x") as f:
                child = subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=False,
                                       env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            fields = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".npz",".json",".sdf",".jsonl")]
            evidence = dict(id=job["id"],tree=job["tree"],split=job["split"],input=job,returncode=child.returncode,
                            inputs=fingerprints(fields+[log]),passes=False,pairs=[])
            try:
                episode = verified_episode(out,job["site"],child.returncode)
                physical = preceding_frames(out,episode)
                pairs = [(z,str(out/"camera_pairs"/f"step_{z['step']:02d}.npz")) for z in physical["steps"]]
                evidence.update(data=episode["data"],contact=physical["contact"],
                      pairs=[z | dict(paired=file) for z,file in pairs if Path(file).is_file()],
                      passes=all(Path(file).is_file() for _,file in pairs))
            except (OSError,ValueError,RuntimeError,KeyError,StopIteration,TypeError) as exc:
                evidence["error"]=str(exc)
            save(event,evidence)
            print(json.dumps({k:evidence.get(k) for k in ("id","tree","split","passes","error")}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker"))
    for key in ("teacher","reserved","plugin","root","output"):
        parser.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=key=="root")
    parser.add_argument("--job")
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.teacher,a.reserved,a.plugin,a.root)
    elif a.command=="record":
        record(a.root)
    else:
        worker(a.root,a.job,a.output)
