"""Prepare original orchard pickup assets without changing the delivered HIL bundle."""

from copy import deepcopy
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory

from .orchard_optics import OVERVIEW, mount_cameras


PARK_66 = (15.482773361486233, 34.77883395193466, .09079789710176323)
PARK_27 = (15.5647, 34.8825, .0908)
BRANCH_66 = "orbot_66_branches.json"
STEM_PLUGIN = "libagribot_orbot_stem_break.so"
CLOCK_PLUGIN = "libagribot_orbot_arm_clock.so"


def branch_geometry():
    return Path(get_package_share_directory("agribot_hil_apple")) / "config" / BRANCH_66


def promote_verified_apple(world, index=66, number=8):
    fruit_link = world.find("model[@name='orchard_background_apples']/link")
    apple = fruit_link.find(f"visual[@name='background_{index}_apple']")
    stalk = fruit_link.find(f"visual[@name='background_{index}_stem']")
    original = world.find("model[@name='harvest_apple_1']")
    name = f"harvest_apple_{number}"
    if world.find(f"model[@name='{name}']") is not None:
        raise ValueError("Original fruit numbering changed")
    live = deepcopy(original)
    live.set("name", name)
    live.find("pose").text = apple.findtext("pose")
    p = list(map(float, live.findtext("pose").split()))
    s = list(map(float, stalk.findtext("pose").split()))
    if not math.isclose(2. * (s[2] - p[2]), .04, abs_tol=1.e-5):
        raise ValueError(f"Original fruit {index} stem calibration differs")
    fruit_link.remove(apple)
    fruit_link.remove(stalk)
    world.append(live)


def prepare(source, output, *, parked, station="66", promote=True, overview=OVERVIEW):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "rdk/mission.json").read_text())
    world_doc = ET.parse(source / "world.sdf")
    world = world_doc.find("world")
    vehicle_doc = ET.parse(source / "vehicle.sdf")
    vehicle = vehicle_doc.find("model")
    if promote:
        promote_verified_apple(world)
        if not parked or station == "27":
            promote_verified_apple(world, 27, 9)
    mount_cameras(vehicle, overview)
    plugin = ET.SubElement(world, "plugin", name="orbot_breakable_stems", filename=STEM_PLUGIN)
    ET.SubElement(plugin, "trace").text = str(output / "stem_trace.jsonl")
    ET.SubElement(plugin, "grip_stiffness_n_m").text = "420"
    for fruit in world.findall("model"):
        if fruit.get("name").startswith("harvest_apple_"):
            ET.SubElement(plugin, "fruit_model").text = fruit.get("name")
    ET.SubElement(world, "plugin", name="orbot_arm_clock", filename=CLOCK_PLUGIN)
    park = {"66": PARK_66, "27": PARK_27, "original": manifest["park"]}[station]
    if parked:
        pose = world.find("gui/camera/pose")
        if pose is not None:
            x, y, yaw = park
            ex = x - .53 * math.cos(yaw) - .92 * math.sin(yaw)
            ey = y - .53 * math.sin(yaw) + .92 * math.cos(yaw)
            dx, dy, dz = x + .20 - ex, y - ey, .49 - 1.24
            pose.text = f"{ex} {ey} 1.24 0 {math.atan2(-dz, math.hypot(dx, dy))} {math.atan2(dy, dx)}"
        # Preserve the arm experiment's render load while leaving HIL navigation sensors intact.
        for link in vehicle.findall("link"):
            for sensor in list(link.findall("sensor")):
                if sensor.get("type") != "contact" and not sensor.get("name", "").startswith(("orbot_", "wrist")):
                    link.remove(sensor)
    physics_rate = world.find("physics/real_time_update_rate")
    if physics_rate is not None:
        physics_rate.text = "1000"
    spawn = [*park[:2], manifest["spawn"][2], park[2]] if parked else manifest["spawn"]
    x, y, z, yaw = spawn
    if vehicle.find("pose") is not None:
        raise ValueError("Expected the original unspawned orchard vehicle")
    ET.SubElement(vehicle, "pose").text = f"{x} {y} {z} 0 0 {yaw}"
    world.append(vehicle)
    world_doc.write(output / "world.sdf", encoding="unicode")
    return spawn


def pickup_stops(manifest):
    # Values are vehicle parking poses, not fruit poses or target identities.
    return [
        {"park": PARK_66, "via": [PARK_66], "geometry": branch_geometry()},
        {"park": PARK_27, "via": [PARK_27], "geometry": branch_geometry()},
    ]
