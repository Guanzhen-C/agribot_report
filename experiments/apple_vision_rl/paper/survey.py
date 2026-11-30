"""Capture one annotated orchard RGB-D observation per fruit from a movable simulation probe."""

import argparse
from collections import Counter, deque
import fcntl
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState
from geometry_msgs.msg import Point, Pose, Quaternion
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image

from camera_sync import fresh_pair
from simulate import gazebo, nsec
from .catalog import file_hash
from .collect import read, save


MODEL = "paper_fruit_rgbd_probe"
TOPIC = "/apple_paper_survey/probe"
WIDTH, HEIGHT, FOV = 320, 240, 1.1
DISTANCE, LIFT = .32, .055


def survey_scene(source, destination):
    tree = ET.parse(source / "world.sdf")
    world = tree.getroot().find("world")
    for plugin in list(world.iter("plugin")):
        if plugin.get("filename") != "libgazebo_ros_state.so":
            for parent in world.iter():
                if plugin in parent:
                    parent.remove(plugin)
                    break
    for model in world.findall("model"):
        if model.get("name", "").startswith("harvest_apple_"):
            model.find("static").text = "true"
    world.find("physics/real_time_update_rate").text = "1600"
    world.append(ET.fromstring(f"""<model name="{MODEL}">
      <static>true</static><pose>0 0 4 0 0 0</pose><link name="probe">
        <sensor name="paper_rgbd" type="depth"><always_on>true</always_on><update_rate>50</update_rate>
          <camera><horizontal_fov>{FOV}</horizontal_fov><image><width>{WIDTH}</width><height>{HEIGHT}</height>
            <format>R8G8B8</format></image><clip><near>0.02</near><far>3.0</far></clip></camera>
          <plugin name="paper_rgbd_camera" filename="libgazebo_ros_camera.so">
            <ros><namespace>/apple_paper_survey</namespace></ros><camera_name>probe</camera_name>
            <frame_name>paper_rgbd_optical</frame_name><min_depth>0.02</min_depth><max_depth>3.0</max_depth>
          </plugin>
        </sensor></link></model>"""))
    tree.write(destination, encoding="utf-8")


def view_transform(site, tree, angle):
    sx, sy, sz, *_ = site["socket_pose"]
    x, y = tree["tree_center"]
    bearing = math.atan2(sy-y, sx-x)+angle
    camera = [sx+DISTANCE*math.cos(bearing), sy+DISTANCE*math.sin(bearing), sz-.032+LIFT]
    target = [sx, sy, sz-.032]
    quaternion = Rotation.from_euler("xyz", [0., math.atan2(LIFT, DISTANCE), bearing+math.pi]).as_quat()
    return camera, quaternion.tolist(), target


class Probe(Node):
    def __init__(self):
        super().__init__("apple_paper_survey")
        self.colors, self.depths = deque(maxlen=10), deque(maxlen=10)
        self.create_subscription(Image, TOPIC + "/image_raw", self.receive_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, TOPIC + "/depth/image_raw", self.receive_depth, qos_profile_sensor_data)
        self.set_state = self.create_client(SetEntityState, "/gazebo/set_entity_state")
        self.get_state = self.create_client(GetEntityState, "/gazebo/get_entity_state")

    def receive_rgb(self, message):
        self.colors.append((nsec(message.header.stamp), message))

    def receive_depth(self, message):
        self.depths.append((nsec(message.header.stamp), message))

    def wait_for_simulator(self):
        if not self.set_state.wait_for_service(timeout_sec=45.) or not self.get_state.wait_for_service(timeout_sec=5.):
            raise TimeoutError("Gazebo survey services unavailable")

    def call(self, client, request):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.)
        if not future.done() or not future.result().success:
            raise RuntimeError(f"Gazebo did not complete {client.srv_name}")
        return future.result()

    def take(self, xyz, quaternion):
        command = EntityState(name=MODEL, reference_frame="world",
                              pose=Pose(position=Point(x=xyz[0], y=xyz[1], z=xyz[2]),
                                        orientation=Quaternion(x=quaternion[0], y=quaternion[1],
                                                               z=quaternion[2], w=quaternion[3])))
        self.call(self.set_state, SetEntityState.Request(state=command))
        observed = self.call(self.get_state, GetEntityState.Request(name=MODEL, reference_frame="world"))
        p, q = observed.state.pose.position, observed.state.pose.orientation
        measured = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
        if math.dist(xyz, measured[:3]) > 1e-5 or abs(np.dot(quaternion, measured[3:])) < 1-1e-5:
            raise RuntimeError("The survey probe did not reach its commanded pose")
        after = nsec(observed.header.stamp)+30_000_000
        deadline = time.monotonic()+4.
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.02)
            pair = fresh_pair(self.colors, self.depths, after, max_skew=1_000_000)
            if pair is not None:
                rgb, depth, _ = pair
                stamp = nsec(rgb.header.stamp)
                break
        else:
            raise TimeoutError("No synchronized RGB-D frames after the survey probe moved")
        if rgb.encoding not in ("rgb8", "bgr8") or depth.encoding != "32FC1":
            raise RuntimeError("Unexpected survey camera encoding")
        if (rgb.width, rgb.height, depth.width, depth.height) != (WIDTH, HEIGHT, WIDTH, HEIGHT):
            raise RuntimeError("Unexpected survey camera resolution")
        color = np.frombuffer(rgb.data, np.uint8).reshape(HEIGHT, rgb.step)[:, :3*WIDTH].reshape(HEIGHT, WIDTH, 3)
        if rgb.encoding == "bgr8":
            color = color[:, :, ::-1]
        distance = np.frombuffer(depth.data, ">f4" if depth.is_bigendian else "<f4").reshape(HEIGHT, depth.step//4)[:, :WIDTH]
        return dict(rgb=color, depth_m=distance, rgb_stamp_ns=stamp, depth_stamp_ns=nsec(depth.header.stamp), camera_in_world=measured)


def visible_pixels(color, depth):
    # Approximate visibility only: check chroma at the annotated center and the nearby rendered surface.
    region = np.s_[HEIGHT//2-8:HEIGHT//2+8, WIDTH//2-8:WIDTH//2+8]
    r, g, b = color[region].astype(np.float32).transpose(2, 0, 1)
    d = depth[region]
    near = np.isfinite(d) & (np.abs(d-(math.hypot(DISTANCE, LIFT)-.032)) < .043)
    return int(np.count_nonzero(near & (r >= 9) & (r >= 1.6*g+4) & (r >= 1.3*b+4)))


def capture(probe, site, tree, directory):
    best = None
    for angle in (0., .68, -.68):
        xyz, quaternion, target = view_transform(site, tree, angle)
        frame = probe.take(xyz, quaternion)
        pixels = visible_pixels(frame["rgb"], frame["depth_m"])
        if best is None or pixels > best["near_center_red_pixels"]:
            best = dict(**frame, site=site["site"], tree=site["tree"], split=site["split"], socket_pose=site["socket_pose"],
                        branch_anchor=site["branch_anchor"], stem_m=site["stem_m"], fruit_center_in_world=target,
                        near_center_red_pixels=pixels, probe_offset_rad=angle)
        if pixels >= 20:
            break
    output = directory / (site["site"]+".npz")
    temp = output.with_name(output.stem+".partial.npz")
    np.savez_compressed(temp, **best)
    temp.replace(output)
    return {"captured": True, "near_center_red_pixels": best["near_center_red_pixels"],
            "visible_by_chroma_depth_check": best["near_center_red_pixels"] >= 20,
            "rgb_stamp_ns": best["rgb_stamp_ns"], "file": str(output.relative_to(directory.parent))}


def run(args):
    catalog_file = args.catalog.resolve()
    catalogue = read(catalog_file)
    for filename, digest in catalogue["fingerprints"].items():
        if file_hash(Path(filename)) != digest:
            raise RuntimeError(f"Survey catalogue asset changed: {filename}")
    trees = read(args.anchors)["trees"]
    if catalogue["fingerprints"].get(str(args.anchors.resolve())) != file_hash(args.anchors.resolve()):
        raise ValueError("Use the same tree anchors as the catalogue")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    frames = root / "images"
    frames.mkdir(exist_ok=True)
    status = root / "survey.json"
    signature = file_hash(catalog_file)
    with (root / "survey.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = read(status) if status.is_file() else {"catalog_sha256": signature, "sites": {}}
        if old["catalog_sha256"] != signature:
            raise ValueError("Survey output already belongs to a different catalogue")
        records = old["sites"]
        todo = [row for row in catalogue["sites"] if not records.get(row["site"], {}).get("captured")]
        if args.limit is not None:
            todo = todo[:args.limit]

        def commit():
            totals = Counter("visible_proxy" if row.get("visible_by_chroma_depth_check") else
                             "captured_low_visibility" if row.get("captured") else "capture_error"
                             for row in records.values())
            counts = dict(totals)
            counts["captured"] = totals["visible_proxy"]+totals["captured_low_visibility"]
            counts["expected"] = len(catalogue["sites"])
            save(status, dict(catalog_sha256=signature, kind="Gazebo RGB-D survey probe, not mounted arm motion or training labels",
                              camera=dict(width=WIDTH, height=HEIGHT, horizontal_fov_rad=FOV), counts=counts, sites=records))
            print(counts, flush=True)

        if not todo:
            commit()
            return
        scene = root / "world.sdf"
        survey_scene(Path(catalogue["source"]), scene)
        rclpy.init()
        probe = Probe()
        try:
            with gazebo(root, root / "gazebo.log") as (process, _):
                probe.wait_for_simulator()
                for i, row in enumerate(todo, start=1):
                    if process.poll() is not None:
                        raise RuntimeError("Gazebo exited; see gazebo.log")
                    site = row["site"]
                    try:
                        records[site] = capture(probe, row, trees[row["tree"]], frames)
                    except TimeoutError as error:
                        records[site] = dict(captured=False, reason=str(error))
                    if i % 32 == 0:
                        commit()
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
            commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("95", "1"):
        parser.error("Use run_survey.sh in its isolated loopback-only ROS domain")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
