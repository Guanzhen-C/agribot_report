import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from rclpy.validate_topic_name import validate_topic_name
import yaml

from experiments.apple_vision_rl.paper.joint_routes import arc
from experiments.apple_vision_rl.paper.cargo_curve import LOOKAHEAD_M, preview_arc
from experiments.apple_vision_rl.paper.mobile_map import blocked_segment
from experiments.apple_vision_rl.paper.route_arc_control import ForwardArc
from agribot_hil_apple import manual_orchard_scene as orchard
from experiments.orbot_baseline.audit_rehang_access import reverse_ingress
from experiments.orbot_baseline.mobile_station import CONTACTS, StationDriver, contact_topic


def test_height_clip_keeps_only_vehicle_band():
    triangle = list(np.array([[0., 0., 0.], [2., 0., 2.], [0., 2., 2.]]))
    clipped = orchard.clip_height(triangle, .5, above=False)
    assert len(clipped) == 3
    assert {tuple(p) for p in clipped} == {(0., 0., 0.), (.5, 0., .5), (0., .5, .5)}


def test_contact_topics_are_valid_and_ground_is_not_a_trunk_hit():
    for i in range(len(CONTACTS)):
        validate_topic_name(contact_topic(i))
    driver = SimpleNamespace(contacts=set())
    ground = SimpleNamespace(collision1_name="vehicle::wheel", collision2_name="orchard::ground_collision")
    trunk = SimpleNamespace(collision1_name="vehicle::wheel", collision2_name="orchard::trunks_collision")
    StationDriver.see_contact(driver, SimpleNamespace(states=[ground, trunk]))
    assert driver.contacts == {("vehicle::wheel", "orchard::trunks_collision")}


def test_reverse_drive_follows_the_same_swept_chassis_poses():
    start, curvature, length = (3., 1., .16), .4, 1.5
    end = arc(start, curvature, length)
    reverse = reverse_ingress(dict(path=[start, end], curvature_m_inv=curvature, arc_length_m=length))
    x, y, yaw = reverse["path"][0]
    ret = arc((x, y, yaw + math.pi), reverse["curvature_m_inv"], length)
    assert np.allclose(ret[:2], start[:2])
    assert math.isclose(math.remainder(ret[2] - start[2] - math.pi, math.tau), 0., abs_tol=1e-9)


@pytest.mark.parametrize("sign", (1, -1))
def test_steering_search_uses_only_clear_preview_poses(sign):
    driver = StationDriver.__new__(StationDriver)
    driver.grid = SimpleNamespace(config={"resolution": .05},
                                  covers_footprint=lambda pose, _: abs(pose[1]) < .002)
    driver.hull, driver.radius = [], 1.3
    speed, rate = .075 * sign, .045
    heading_offset = 0. if sign == 1 else math.pi
    reference = ForwardArc((0., 0., heading_offset), 1.15, 0., driver.radius)
    driver.steer_with_clearance = False
    with pytest.raises(RuntimeError, match="protected map clearance"):
        driver.checked_steering((0., 0.), 0., speed, rate, reference, sign, heading_offset)
    driver.steer_with_clearance = True
    chosen = driver.checked_steering((0., 0.), 0., speed, rate, reference, sign, heading_offset)
    assert chosen[0] == speed
    assert abs(chosen[1]) < abs(rate)
    preview = preview_arc((0., 0.), 0., *chosen, length=sign * LOOKAHEAD_M)
    assert blocked_segment(driver.grid, preview, driver.hull) is None


def test_navigation_map_keeps_registration_and_existing_obstacles(tmp_path, monkeypatch):
    source = np.full((16, 16), 254, dtype=np.uint8)
    source[2, 2], source[3, 4] = 0, 205
    Image.fromarray(source).save(tmp_path / "source.pgm")
    cfg = {"image": "source.pgm", "resolution": .25, "origin": [-1., -1., 0.],
           "negate": 0, "occupied_thresh": .65, "free_thresh": .196}
    original = tmp_path / "source.yaml"
    original.write_text(yaml.safe_dump(cfg))
    vertices = np.array([[0., 0., .3], [.9, 0., .3], [0., .9, .3],
                         [1.5, 1.5, 1.1], [2.5, 1.5, 1.1], [1.5, 2.5, 1.1]])
    groups = np.array([[0, 1, 2], [3, 4, 5]])
    branches = SimpleNamespace(vertices=vertices, triangles=groups,
                               low=vertices[groups].min(axis=1), high=vertices[groups].max(axis=1))
    monkeypatch.setattr(orchard, "OrchardBranches", lambda _: branches)
    derived = orchard.orchard_navigation_map(Path("unused.world"), original, tmp_path)
    out = yaml.safe_load(derived.read_text())
    assert out == cfg | {"image": "orchard_navigation.pgm"}
    with Image.open(derived.parent / out["image"]) as image:
        marked = np.asarray(image)
    assert np.array_equal(marked[source != 254], source[source != 254])
    assert marked[11, 5] == 0
    assert marked[5, 11] == 254  # Crown above the chassis band is not a navigation wall.
