import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from agribot_hil_apple.audit_mission import visual_stem_sequence
from agribot_hil_apple.orbot import latest_pair
from agribot_hil_apple.orchard_optics import CAMERAS, mount_cameras
from agribot_hil_apple.orchard_rgbd import Camera, apples
from agribot_hil_apple.orchard_visual_scene import promote_verified_apple


def test_only_post_motion_synchronized_frames_are_accepted():
    rgb = [(20, "old rgb"), (26, "rgb"), (31, "near rgb")]
    depth = [(20, "old depth"), (26, "depth"), (32, "near depth")]
    assert latest_pair(rgb, depth, 26, 0) is None
    assert latest_pair(rgb, depth, 20, 0) == ("rgb", "depth", 26)
    assert latest_pair(rgb, depth, 26, 1) == ("near rgb", "near depth", 32)


def test_red_seed_in_shaded_original_orchard_requires_metric_depth():
    camera = Camera(np.zeros(3), Rotation.identity(), math.radians(80))
    shape = 120, 160
    row, col = np.indices(shape)
    ray = camera.points(row.ravel(), col.ravel(), np.ones(row.size), shape)
    center = np.array([.43, .04, .02])
    t = ray @ center
    length = np.sum(ray * ray, axis=1)
    disc = t*t - length * (center @ center - .032**2)
    hit = disc >= 0
    depth = np.full(row.size, np.inf)
    depth[hit] = (t[hit] - np.sqrt(disc[hit])) / length[hit]
    rgb = np.zeros((row.size, 3), np.uint8)
    rgb[hit] = [28, 12, 16]
    fruit, = apples(rgb.reshape(*shape, 3), depth.reshape(shape), camera)
    np.testing.assert_allclose(fruit.center, center, atol=.002)
    assert not list(apples(rgb.reshape(*shape, 3), np.full(shape, np.inf), camera))


def test_verified_orchard_uses_same_fruit_pose_and_mounts_all_three_cameras():
    repo = Path(__file__).resolve().parents[4]
    world = ET.parse(repo/'resources/hil/scenarios/ackermann_apple/world.sdf').find("world")
    base = world.find("model[@name='orchard_background_apples']/link")
    pose = base.findtext("visual[@name='background_66_apple']/pose")
    original_length = len(base.findall("visual"))
    promote_verified_apple(world)
    assert world.findtext("model[@name='harvest_apple_8']/pose") == pose
    assert len(base.findall("visual")) == original_length - 2
    vehicle = ET.Element("model")
    for link in ("base_link", "manipulator_gripper_shell"):
        ET.SubElement(vehicle, "link", name=link)
    mount_cameras(vehicle)
    assert [s.findtext("plugin/camera_name") for s in vehicle.findall("link/sensor")] == list(CAMERAS)


def test_audit_requires_native_bilateral_break_and_intentional_release():
    model = "harvest_apple_8"
    trace = [dict(fruit=model, event="established_grip", sim_s=2., stem_broken=False),
             dict(fruit=model, event="break", sim_s=3., left=True, right=True),
             dict(fruit=model, event="opened_grip", sim_s=4.)]
    receipts = (dict(sim_time=2.1), dict(sim_time=3.1), dict(sim_time=5., evidence={"inside_tray": True}))
    assert visual_stem_sequence(model, trace, *receipts)
    assert not visual_stem_sequence(model, [], *receipts)
    trace[1]["right"] = False
    assert not visual_stem_sequence(model, trace, *receipts)
