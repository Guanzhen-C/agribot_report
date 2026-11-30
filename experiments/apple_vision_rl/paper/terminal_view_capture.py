"""Render checked wrist poses, then repeat each terminal ray field without its stem visual."""

import argparse
from contextlib import contextmanager
import copy
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import TCP
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .terminal_view_plan import SCHEMA


WIDTH, HEIGHT = 640, 480
SHELL = "manipulator_gripper_shell"
VISUALS = ("manipulator_link6",SHELL,"manipulator_finger1","manipulator_finger2")
PHASES = ("early","middle","terminal")


def compose(base, local):
    r,q = Rotation.from_quat(base[3:]),Rotation.from_quat(local[3:])
    return [*(base[:3]+r.apply(local[:3])),*(r*q).as_quat()]


def crop_world(source, dest, remove=()):
    from parked_scene import mount_camera, words
    from .body_capture import urdf_link_frames
    from .stem_counterfactual_views import remove_stems
    from .survey import MODEL, survey_scene

    survey_scene(source,dest)
    tree = ET.parse(dest)
    link = tree.find(f"world/model[@name='{MODEL}']/link")
    link.remove(link.find("sensor"))
    mount_camera(link)
    camera = link.find("sensor")
    camera.find("plugin/ros/namespace").text = "/apple_paper_survey"
    camera.find("plugin/camera_name").text = "probe"
    transforms = urdf_link_frames(ET.parse(source/"vehicle.urdf").getroot())
    vehicle = ET.parse(source/"vehicle.sdf").find("model")
    origin,attitude = transforms[SHELL]
    for name in VISUALS:
        part,r = transforms[name]
        for source_visual in vehicle.findall(f"link[@name='{name}']/visual"):
            visual = copy.deepcopy(source_visual)
            visual.set("name",name+"_"+visual.get("name"))
            pose = visual.find("pose")
            loc = np.zeros(6) if pose is None else np.fromstring(pose.text,sep=" ")
            if loc.shape!=(6,) or (pose is not None and pose.attrib):
                raise ValueError("Expected a link-local source visual")
            if pose is None:
                pose = ET.SubElement(visual,"pose")
            translation = attitude.inv().apply(part+r.apply(loc[:3])-origin)
            rotation = attitude.inv()*r*Rotation.from_euler("xyz",loc[3:])
            pose.text = words([*translation,*rotation.as_euler("xyz")])
            link.append(visual)
    tree.write(dest,encoding="utf-8")
    if remove:
        remove_stems(dest,remove)


def wrist_probe():
    from gazebo_msgs.msg import EntityState
    from gazebo_msgs.srv import GetEntityState, SetEntityState
    from geometry_msgs.msg import Point, Pose, Quaternion
    import rclpy

    from camera_sync import fresh_pair
    from simulate import nsec
    from .survey import MODEL, Probe

    class RenderedWrist(Probe):
        def take_shell(self, request):
            xyz,quat = request[:3],request[3:]
            raw = EntityState(name=MODEL,reference_frame="world",
                pose=Pose(position=Point(x=xyz[0],y=xyz[1],z=xyz[2]),
                          orientation=Quaternion(x=quat[0],y=quat[1],z=quat[2],w=quat[3])))
            self.call(self.set_state,SetEntityState.Request(state=raw))
            result = self.call(self.get_state,GetEntityState.Request(name=MODEL,reference_frame="world"))
            p,q = result.state.pose.position,result.state.pose.orientation
            observed = [p.x,p.y,p.z,q.x,q.y,q.z,q.w]
            if math.dist(xyz,observed[:3])>1.e-6 or abs(np.dot(observed[3:],quat))<1.-1.e-6:
                raise RuntimeError("Wrist fixture did not reach the requested calibrated shell pose")
            cutoff = nsec(result.header.stamp)+35_000_000
            deadline = time.monotonic()+5.
            while time.monotonic()<deadline:
                rclpy.spin_once(self,timeout_sec=.02)
                pair = fresh_pair(self.colors,self.depths,cutoff,max_skew=100_000)
                if pair is not None:
                    color,depth,_ = pair
                    break
            else:
                raise TimeoutError("No synchronized pair after moving the visual wrist fixture")
            if (color.width,color.height,depth.width,depth.height)!=(WIDTH,HEIGHT,WIDTH,HEIGHT):
                raise ValueError("The mounted wrist resolution changed")
            if color.encoding not in ("rgb8","bgr8") or depth.encoding!="32FC1":
                raise ValueError("The mounted wrist encoding changed")
            rgb = np.frombuffer(color.data,np.uint8).reshape(HEIGHT,color.step)[:,:3*WIDTH].reshape(HEIGHT,WIDTH,3)
            if color.encoding=="bgr8":
                rgb = rgb[:,:,::-1]
            d = np.frombuffer(depth.data,">f4" if depth.is_bigendian else "<f4").reshape(HEIGHT,depth.step//4)[:,:WIDTH]
            return dict(wrist_rgb=rgb,wrist_depth_m=d,depth_stamp_ns=nsec(depth.header.stamp),
                        rgb_stamp_ns=nsec(color.header.stamp),shell_in_world=observed)

    return RenderedWrist()


@contextmanager
def camera_session(directory):
    import rclpy
    from simulate import gazebo
    from .collect import simulation_slot

    with simulation_slot():
        rclpy.init()
        probe = wrist_probe()
        try:
            with gazebo(directory,directory/"gazebo.log") as (process,_):
                probe.wait_for_simulator()
                yield probe,process
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()


def lookup(root, trees):
    if trees is None:
        path = root/"mechanics.json"
        data = read(path)
        require_hashes(data["inputs"])
        if data["schema"]!=SCHEMA:
            raise ValueError("Need primary screened actions")
        return data["records"],[path]
    paths = [root/"screen"/f"{tree:03d}.json" for tree in sorted(trees)]
    return [read(path) for path in paths],paths


def take(probe, base, phase, path, *, depth_only):
    shell = phase["shell"]
    target = np.asarray(shell[:3])+Rotation.from_quat(shell[3:]).apply(TCP)
    if math.dist(target,phase["tcp"][:3])>.00025 or abs(np.dot(shell[3:],phase["tcp"][3:]))<1.-1.e-6:
        raise ValueError("Wrist and TCP calibration disagree with the checked robot transforms")
    measured = probe.take_shell(compose(base,shell))
    if depth_only:
        measured.pop("wrist_rgb")
    np.savez_compressed(path,**measured,tcp_in_base=phase["tcp"],base_in_world=base,joint_positions=phase["joints"])
    return dict(path=str(path),sha256=file_hash(path),depth_stamp_ns=measured["depth_stamp_ns"])


def capture(root, output, trees=None):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("Use isolated local Gazebo, never the vehicle or bench")
    protocol = root/"protocol.json"
    data = read(protocol)
    require_hashes(data["inputs"])
    catpath = Path(data["catalogue"])
    cat = read(catpath)
    require_hashes(cat["fingerprints"])
    rows,files = lookup(root,trees)
    selected = [r for r in rows if r["selected"] is not None]
    if not selected:
        raise ValueError("No checked poses available")
    output.mkdir(parents=True,exist_ok=False)
    source = Path(cat["source"])
    audit = {r["tree"]:dict(r,frames={}) for r in rows}
    for variant in ("native","without_target_stem"):
        folder = output/variant
        folder.mkdir()
        removed = [r["site"] for r in selected] if variant!="native" else []
        crop_world(source,folder/"world.sdf",removed)
        with camera_session(folder) as (probe,process):
            for row in selected:
                selected_station = row["selected"]
                base = selected_station["station"]["base"]
                records = audit[row["tree"]]["frames"]
                for action in selected_station["actions"]:
                    i = action["index"]
                    sample = records.setdefault(str(i),{})
                    phases = PHASES if variant=="native" else ("terminal",)
                    for name in phases:
                        if process.poll() is not None:
                            raise RuntimeError("Gazebo ended before the frozen action census")
                        destination = folder/f"{row['tree']:03d}_{i:02d}_{name}.npz"
                        try:
                            entry = take(probe,base,action["poses"][name],destination,depth_only=bool(removed))
                        except (RuntimeError,TimeoutError) as error:
                            entry = dict(error=str(error))
                        sample[name if not removed else "terminal_without_stem"] = entry
                print(json.dumps(dict(tree=row["tree"],variant=variant,actions=len(records))),flush=True)
                save(folder/f"{row['tree']:03d}.json",records)
    folders = [output/n for n in ("native","without_target_stem")]
    datasets = [f for d in folders for f in d.glob("*.json")]
    save(output/"capture.json",dict(schema=SCHEMA,records=list(audit.values()),catalogue=str(catpath),
         inputs=fingerprints([protocol,catpath,Path(__file__),*files,*datasets,*(d/"world.sdf" for d in folders)]),
         scope="Native orchard rendering, same arm link6, shell and fixed-open jaws at checked FK; "
               "no other arm/body geometry, vehicle or manipulator dynamics, nor contact labels. "
               "Altered stem visuals are separate supervision only."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--trees",type=int,nargs="+")
    a=p.parse_args()
    capture(a.root,a.output,a.trees)


if __name__=="__main__":
    main()
