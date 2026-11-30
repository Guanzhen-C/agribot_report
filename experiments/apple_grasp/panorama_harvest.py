"""Search with a central RGB panorama, then hand a coarse target to the wrist RGB-D."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label
from scipy.spatial.transform import Rotation

from experiments.orbot_baseline.vision import Fruit


SECTORS = {"front": 0., "left": math.pi/2, "rear": math.pi, "right": -math.pi/2}
MOUNT = np.array([0., 0., .95])
PITCH = .26
FOV = math.radians(104.)
APPLE_RADIUS = .035


def mount(engine, world):
    doc = ET.parse(world)
    base = doc.find("world/model[@name='hil_ackermann']/link[@name='base_link']")
    for previous in list(base.findall("sensor")):
        if previous.get("name", "").startswith("orbot_overview_"):
            base.remove(previous)
    for sector, yaw in SECTORS.items():
        name = f"panorama_{sector}"
        engine.mount_overview(base, (*MOUNT, 0., PITCH, yaw))
        sensor = base.find("sensor[@name='apple_task_overview']")
        sensor.set("name", name)
        sensor.find("plugin").set("name", name)
        sensor.find("plugin/camera_name").text = name
        sensor.find("plugin/frame_name").text = f"{name}_optical"
        sensor.find("camera/horizontal_fov").text = str(FOV)
        sensor.find("camera/image/width").text = "480"
        sensor.find("camera/image/height").text = "360"
        sensor.find("update_rate").text = "5"
    doc.write(world, encoding="utf-8")


@dataclass(frozen=True)
class Sighting:
    stamp: int
    sector: str
    pixel: tuple
    pixels: int
    origin: np.ndarray
    ray: np.ndarray
    distance: float
    moving: bool

    @property
    def center(self):
        return self.origin + self.ray * self.distance


def component_spots(marked):
    components, _ = label(marked, structure=np.ones((3, 3)))
    height, width = marked.shape
    for index, bounds in enumerate(find_objects(components), 1):
        if bounds is None:
            continue
        rows, cols = bounds
        h, w = rows.stop-rows.start, cols.stop-cols.start
        if min(w,h) < 4 or not .55 <= w/h <= 1.65:
            continue
        if rows.start == 0 or cols.start == 0 or rows.stop == height or cols.stop == width:
            continue
        area = int(np.count_nonzero(components[bounds] == index))
        if area >= .38*h*w:
            yield (float((cols.start+cols.stop-1)/2), float((rows.start+rows.stop-1)/2)), area, .5*max(w,h)


def spots(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    marked = (r >= 20) & (r-g >= 10) & (r-b >= 8) & (g*100 <= r*58) & (b*100 <= r*68)
    original = list(component_spots(marked))
    yield from original
    # A saturated red core can separate fruit from neighboring red-brown wood.
    bright = (r >= 40) & (r-g >= 23) & (r-b >= 20) & (g*100 <= r*35) & (b*100 <= r*49)
    for pixel, area, radius in component_spots(bright):
        if all(math.dist(pixel, center) > max(3., .35*size) for center, _, size in original):
            yield pixel, area, radius


def sightings(rgb, sector, stamp, position, orientation, moving):
    height, width = rgb.shape[:2]
    focal = width/(2*math.tan(FOV/2))
    rotation = orientation * Rotation.from_euler("xyz", [0., PITCH, SECTORS[sector]])
    origin = position + orientation.apply(MOUNT)
    for (x,y), area, radius in spots(rgb):
        ray = np.array([1., (width/2-.5-x)/focal, (height/2-.5-y)/focal])
        distance = APPLE_RADIUS*focal*np.linalg.norm(ray)/radius
        if .18 <= distance <= 3.2:
            yield Sighting(stamp, sector, (x,y), area, origin, rotation.apply(ray/np.linalg.norm(ray)), distance, moving)


def motion_track(anchor, history):
    """Use the stationary ray to reject ambiguous sightings and intersect moving rays."""
    guessed = anchor.center
    votes = {}
    for old in history:
        if not old.moving or old.stamp >= anchor.stamp:
            continue
        separation = np.linalg.norm(old.origin - anchor.origin)
        if separation < .045 or np.linalg.norm(old.center-guessed) > .19:
            continue
        normal = np.cross(anchor.ray, old.ray)
        spread = float(normal @ normal)
        if spread < .003:
            continue
        delta = old.origin-anchor.origin
        distance = float(np.cross(delta, old.ray) @ normal / spread)
        if (abs(delta @ normal)/math.sqrt(spread) > .019 or abs(distance-anchor.distance) > .19
                or distance < .18 or (anchor.origin+distance*anchor.ray-old.origin) @ old.ray < .12):
            continue
        cell = tuple(np.round(old.origin[:2]/.05).astype(int))
        votes.setdefault(cell, []).append(distance)
    if len(votes) < 2:
        return None
    distances = np.array([np.median(group) for group in votes.values()])
    center = np.median(distances)
    central = distances[np.abs(distances-center) < .065]
    if len(central) < 2:
        return None
    return anchor.origin+float(np.median(central))*anchor.ray, len(central), float(np.ptp(central))


class Panorama:
    def __init__(self, instruction=None):
        self.instruction = instruction
        self.frames = {}
        self.history = deque(maxlen=14000)
        self.poses = deque(maxlen=64)
        self.lock = threading.Lock()
        self.failure = None

    @contextmanager
    def record(self, output):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image as CameraImage
        from experiments.apple_vision_rl.full_local import BASE_TRUTH, nsec
        from experiments.apple_vision_rl.paper.continuous_orchard_live import image_array

        node = rclpy.create_node("apple_body_panorama")
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        stopped = threading.Event()

        def odometry(msg):
            p,q = msg.pose.pose.position,msg.pose.pose.orientation
            v = msg.twist.twist.linear
            self.poses.append((nsec(msg.header.stamp), np.array([p.x,p.y,p.z]),
                               Rotation.from_quat([q.x,q.y,q.z,q.w]), math.hypot(v.x,v.y) > .012))

        with (output / "panorama_sightings.jsonl").open("x", buffering=1) as log:
            def image(msg, sector):
                timestamp = nsec(msg.header.stamp)
                if not self.poses or not timestamp:
                    return
                match = min(self.poses, key=lambda row: abs(timestamp-row[0]))
                if abs(timestamp-match[0]) > 110_000_000:
                    return
                rgb = image_array(msg)
                found = list(sightings(rgb, sector, timestamp, *match[1:]))
                with self.lock:
                    self.frames[sector] = timestamp, rgb, found
                    self.history.extend(found)
                t, position, rotation, moving = match
                row = dict(stamp_ns=timestamp, odometry_ns=t, sector=sector, moving=moving,
                           base_in_world=[*position, *rotation.as_quat()], count=len(found),
                           detections=[dict(pixel=s.pixel, apparent_range_m=s.distance) for s in found])
                log.write(json.dumps(row, allow_nan=False) + "\n")

            node.create_subscription(Odometry, BASE_TRUTH, odometry, qos_profile_sensor_data)
            for sector in SECTORS:
                node.create_subscription(CameraImage, f"/apple_rl/panorama_{sector}/image_raw",
                                         lambda msg, side=sector: image(msg, side), qos_profile_sensor_data)

            def spin():
                try:
                    while not stopped.is_set():
                        executor.spin_once(timeout_sec=.05)
                except (RuntimeError, ValueError) as error:
                    self.failure = error

            thread = threading.Thread(target=spin, name="orchard-panorama", daemon=True)
            thread.start()
            try:
                yield
            finally:
                stopped.set()
                thread.join()
                executor.remove_node(node)
                executor.shutdown()
                node.destroy_node()

    def locate(self, arm, output, metrics, base, *, for_agent=False):
        from experiments.orbot_baseline.run import NoReachableFruit

        after = arm.get_clock().now().nanoseconds
        until = time.monotonic()+6.
        while time.monotonic() < until and self.failure is None:
            with self.lock:
                frames = dict(self.frames)
                if set(frames) == set(SECTORS) and all(frame[0] > after for frame in frames.values()):
                    history = list(self.history)
                    break
            time.sleep(.04)
        else:
            raise NoReachableFruit(f"Four fresh panorama sectors were unavailable: {self.failure}")

        orientation = Rotation.from_quat(base[3:]).inv()
        shoulder_msg = arm.fk(link="manipulator_link1").position
        shoulder = [shoulder_msg.x, shoulder_msg.y, shoulder_msg.z]
        candidates = []
        for sector, (_, _, detections) in frames.items():
            for spot in detections:
                track = motion_track(spot, history)
                if track is None:
                    continue
                world, support, scatter = track
                position = orientation.apply(world-base[:3])
                reach = float(np.linalg.norm(position-shoulder))
                if not (.13 < reach < .60 and .25 < position[2] < 1.15 and position[0] > .07):
                    continue
                candidates.append((reach, sector, Fruit(position, APPLE_RADIUS, spot.pixels, scatter), spot, support))
        candidates.sort(key=lambda item: (item[0], -item[-1]))
        unique = []
        for candidate in candidates:
            if not any(np.linalg.norm(candidate[2].center-entry[2].center) < .048 for entry in unique):
                unique.append(candidate)
        metrics["panorama"] = dict(mount_in_base_m=MOUNT.tolist(), sectors=list(SECTORS),
                                    moving_sightings=sum(spot.moving for spot in history), candidates=[])
        summary = metrics["panorama"]
        for sector, (_, rgb, _) in frames.items():
            annotated = Image.fromarray(rgb)
            draw = ImageDraw.Draw(annotated)
            for index, (_, side, fruit, spot, support) in enumerate(unique[:6], 1):
                if side != sector:
                    continue
                x,y = spot.pixel
                draw.ellipse((x-9,y-9,x+9,y+9), outline="yellow", width=2)
                draw.text((x+10,y-9), str(index), fill="yellow", stroke_width=1, stroke_fill="black")
                summary["candidates"].append(dict(id=index, sector=side, center_in_base_m=fruit.center.tolist(),
                                                   motion_viewpoints=support, ray_spread_m=fruit.residual))
            annotated.save(output / f"panorama_{sector}.jpg", quality=86)
        if for_agent:
            summary.update(selection="deepseek-flash-agent", instruction=self.instruction)
        elif not unique:
            raise NoReachableFruit("No reachable apple linked to multiple panorama observations during the approach")
        elif self.instruction:
            from panorama_selector import choose

            summary.update(selection="deepseek-flash", instruction=self.instruction)
            chosen = choose(self.instruction, summary["candidates"], output, tuple(frames))
            summary["selected_id"] = chosen
            arm.event("deepseek_visual_target", provider="deepseek-flash", selected_id=chosen,
                      candidate_ids=[row["id"] for row in summary["candidates"]])
            unique = [unique[chosen-1]]
        else:
            summary["selection"] = "local vision"
        return [entry[:3] for entry in unique[:6]]
