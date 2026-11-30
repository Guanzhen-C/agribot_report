"""Compose the ordinary navigation chassis with the tested orchard picking assembly."""

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import yaml

from .orchard_visual_scene import prepare
from .orchard_optics import OVERVIEW
from .manual_orchard_fruit import partition_orchard_fruit
from .orchard_rehang import load_rehang


ORCHARD_STEERING_RAD = .46
WOOD_OBSTACLE_BAND_M = (-.09, .58)


def clip_height(points, z, above):
    clipped = []
    for a, b in zip(points[-1:] + points[:-1], points, strict=True):
        sa, sb = (a[2] >= z, b[2] >= z) if above else (a[2] <= z, b[2] <= z)
        if sa != sb:
            clipped.append(a + ((z - a[2]) / (b[2] - a[2])) * (b - a))
        if sb:
            clipped.append(b)
    return clipped


def add_wood_to_map(pixels, pixel_at, occupied, branches, bounds=None):
    """Rasterize the collision mesh, not the decorative canopy or fruit."""
    low, high = WOOD_OBSTACLE_BAND_M
    include = (branches.low[:, 2] <= high) & (branches.high[:, 2] >= low)
    if bounds is not None:
        a, b = bounds
        include &= np.all(branches.high[:, :2] >= a, axis=1)
        include &= np.all(branches.low[:, :2] <= b, axis=1)
    output = pixels.copy()
    draw = ImageDraw.Draw(output)
    for triangle in branches.triangles[include]:
        polygon = clip_height(list(branches.vertices[triangle]), low, True)
        polygon = clip_height(polygon, high, False)
        if len(polygon) >= 3:
            draw.polygon([pixel_at(*point[:2]) for point in polygon], fill=occupied)
    return output


def orchard_navigation_map(world, base_map, output):
    """Write a derived simulation-only occupancy map with the original registration."""
    config = yaml.safe_load(base_map.read_text())
    ox, oy, yaw = config["origin"]
    resolution = config["resolution"]
    negate = config["negate"]
    if yaw != 0. or not math.isfinite(resolution) or resolution <= 0. or negate not in (0, 1):
        raise ValueError("Expected the original north-aligned orchard map")
    with Image.open(base_map.parent / config["image"]) as pixels:
        if pixels.mode != "L":
            raise ValueError("Expected a grayscale orchard occupancy map")
        bounds = ([ox, oy], [ox + resolution * pixels.width, oy + resolution * pixels.height])

        def to_pixel(x, y):
            return (x - ox) / resolution, pixels.height - (y - oy) / resolution

        derived = add_wood_to_map(pixels, to_pixel, 255 if negate else 0, OrchardBranches(world), bounds)
        changed = int(np.count_nonzero(np.asarray(derived) != np.asarray(pixels)))
    image = output / "orchard_navigation.pgm"
    derived.save(image)
    path = output / "orchard_navigation.yaml"
    path.write_text(yaml.safe_dump(config | {"image": image.name}, sort_keys=False))
    (output / "orchard_navigation_map.json").write_text(json.dumps({
        "base_map": str(base_map.resolve()), "solid_wood_band_m": WOOD_OBSTACLE_BAND_M,
        "marked_cells": changed, "origin": config["origin"], "resolution": resolution,
    }, indent=2) + "\n")
    return path


def drive_geometry(vehicle):
    drive = vehicle.find("plugin[@name='ackermann_drive']")
    wheelbase = float(drive.findtext("wheelbase"))
    track = float(drive.findtext("front_track_width"))
    radius = wheelbase / math.tan(ORCHARD_STEERING_RAD)
    return drive, radius, math.atan2(wheelbase, radius - track/2)


def swept_footprint(footprint, geometry, steering):
    """Keep the full front-tire envelope throughout steering, plus side clearance."""
    left, right = (geometry["bodyExtents"][k] for k in ("leftM", "rightM"))
    for wheel in geometry["wheelCenters"]:
        _, y, _ = wheel["position"]
        radius = wheel["radiusM"] or geometry["wheelRadiusM"]
        half_width = (wheel["widthM"] or geometry["wheelWidthM"]) / 2
        angle = min(steering, math.atan2(radius, half_width)) if wheel["steering"] else 0.
        extent = radius * math.sin(angle) + half_width * math.cos(angle)
        left, right = max(left, y + extent), max(right, -y + extent)
    return [[x, left + .06 if y > 0 else -right - .06] for x, y in footprint]


def configured_world(source, output, configured_vehicle, spawn, *, published_urdf, fixed_parking, rehang=None):
    from camera_trial import RANKED_RIGHT_YAW, fruit_fill
    from slim_jaws import stage as stage_slim_jaws

    left, right = OVERVIEW
    prepare(source, output, parked=False, promote=False, overview=(left, (*right[:-1], RANKED_RIGHT_YAW)))
    path = output / "world.sdf"
    document = ET.parse(path)
    world = document.find("world")
    calibrated = world.find("model[@name='hil_ackermann']")
    vehicle = ET.parse(configured_vehicle).find("model")
    vehicle.set("name", "hil_ackermann")
    drive, _, inner_steering = drive_geometry(vehicle)
    drive.find("max_steering_angle").text = str(ORCHARD_STEERING_RAD)
    for side in ("left", "right"):
        limit = vehicle.find(f"joint[@name='front_{side}_steering_joint']/axis/limit")
        limit.find("lower").text = str(-inner_steering)
        limit.find("upper").text = str(inner_steering)

    def arm_part(element):
        return element.get("name", "").startswith(("manipulator_", "vehicle_manipulator_", "hil_gripper_"))

    for child in list(vehicle):
        if arm_part(child) or child.tag == "pose":
            vehicle.remove(child)
    for child in calibrated:
        if arm_part(child):
            vehicle.append(deepcopy(child))

    # Keep navigation sensors, drive topics and geometry from the ordinary launch.
    base = vehicle.find("link[@name='base_link']")
    for child in calibrated.find("link[@name='base_link']"):
        if child.get("name", "").startswith(("cargo_", "orbot_overview_")):
            base.append(deepcopy(child))
    x, y, z, yaw = spawn
    ET.SubElement(vehicle, "pose").text = f"{x} {y} {z} 0 0 {yaw}"
    world.remove(calibrated)
    world.append(vehicle)
    if rehang is not None:
        applied = load_rehang(world, rehang, source / "world.sdf")
        (output / "rehang.json").write_text(json.dumps({"source": str(rehang), "moved": applied}) + "\n")
    partition_orchard_fruit(world)
    ET.SubElement(world, "plugin", name="collection_fixed_parking", filename=str(fixed_parking))
    document.write(path, encoding="unicode")
    rdk = output / "rdk"
    rdk.mkdir()
    manifest = json.loads((source / "rdk/mission.json").read_text())
    manifest.update(can_required_for_motion=False, hpm6750_enabled=False)
    (rdk / "mission.json").write_text(json.dumps(manifest))
    shutil.copyfile(source / "rdk/arm_moveit.yaml", rdk / "arm_moveit.yaml")
    shutil.copyfile(source / "vehicle.urdf", output / "vehicle.urdf")
    (output / "gripper.json").write_text(json.dumps(stage_slim_jaws(output)))
    ordinary_robot = ET.parse(published_urdf)
    ranked_robot = ET.parse(output / "vehicle.urdf")
    for index in (1, 2):
        link = f"link[@name='manipulator_finger{index}']"
        ordinary, ranked = ordinary_robot.find(link), ranked_robot.find(link)
        for tag in ("visual", "collision"):
            for child in ordinary.findall(tag):
                ordinary.remove(child)
            ordinary.extend(deepcopy(ranked.findall(tag)))
    ordinary_robot.write(output / "navigation.urdf", encoding="unicode")
    (output / "fruit_fill.json").write_text(json.dumps({"textured_apple_visuals": fruit_fill(path)}))
    return path


class OrchardBranches:
    """Crop the original trunk collision mesh around the actual stopped base."""

    def __init__(self, world_path):
        world = ET.parse(world_path).find("world")
        collision = world.find(
            "model[@name='orchard_geometry']/link/collision[@name='trunks_collision']")
        uri = urlsplit(collision.findtext("geometry/mesh/uri"))
        if (uri.scheme != "file" or uri.netloc or collision.find("pose") is not None
                or collision.find("geometry/mesh/scale") is not None):
            raise ValueError("Expected the original unscaled orchard trunk mesh")
        doc = ET.parse(Path(unquote(uri.path)))
        if doc.findtext(".//{*}up_axis") != "Z_UP":
            raise ValueError("Expected the original Z-up orchard coordinates")
        node, = doc.findall(".//{*}visual_scene/{*}node")
        mesh, = doc.findall(".//{*}geometry/{*}mesh")
        matrix = np.fromstring(node.findtext("{*}matrix"), sep=" ").reshape(4, 4)
        vertices = mesh.find("{*}vertices")
        xyz_id = vertices.find("{*}input[@semantic='POSITION']").get("source").removeprefix("#")
        xyz = np.fromstring(mesh.findtext(f"{{*}}source[@id='{xyz_id}']/{{*}}float_array"), sep=" ").reshape(-1, 3)
        self.vertices = xyz @ matrix[:3, :3].T + matrix[:3, 3]
        groups = []
        for triangles in mesh.findall("{*}triangles"):
            column = int(triangles.find("{*}input[@semantic='VERTEX']").get("offset"))
            stride = max(int(entry.get("offset")) for entry in triangles.findall("{*}input")) + 1
            indices = np.fromstring(triangles.findtext("{*}p"), sep=" ", dtype=int)
            groups.append(indices.reshape(-1, stride)[:, column].reshape(-1, 3))
        self.triangles = np.concatenate(groups)
        faces = self.vertices[self.triangles]
        self.low, self.high = faces.min(axis=1), faces.max(axis=1)

    def save_near(self, base, output):
        xy = np.asarray(base[:2])
        low, high = np.r_[xy - 1.45, -.25], np.r_[xy + 1.45, 1.70]
        selected = self.triangles[np.all(self.high >= low, axis=1) & np.all(self.low <= high, axis=1)]
        if not selected.size:
            raise RuntimeError("No orchard branches near this route endpoint")
        used, renumbered = np.unique(selected, return_inverse=True)
        output.write_text(json.dumps(dict(vertices_in_world=self.vertices[used].tolist(),
                                          triangles=renumbered.reshape(-1, 3).tolist())))
        return output
