"""Activate original decorative fruit as physics bodies near a manual stop."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import re
import time
import xml.etree.ElementTree as ET

from gazebo_msgs.srv import DeleteEntity, SpawnEntity
import rclpy


TILE_PREFIX = "orchard_fruit_tile_"
DYNAMIC_BASE = 10000
ACTIVATION_RADIUS_M = 1.10  # Covers the shoulder offset and the full RGB-D reach gate.
TILE_WIDTH_M = 3.
MANUAL_STEM_PLUGIN = "libagribot_orbot_manual_stem_break.so"


@dataclass(frozen=True)
class FruitVisuals:
    index: int
    tile: str
    apple: ET.Element
    stem: ET.Element

    @property
    def socket(self):
        return tuple(map(float, self.apple.findtext("pose").split()))

    @property
    def name(self):
        return f"harvest_apple_{DYNAMIC_BASE + self.index}"


def fruit_pairs(link, tile):
    visuals = {part.get("name"): part for part in link.findall("visual")}
    if len(visuals) != len(link.findall("visual")):
        raise ValueError("Duplicate orchard background visual")
    ids = set()
    for name in visuals:
        match = re.fullmatch(r"background_([0-9]+)_(apple|stem)", name)
        if not match:
            raise ValueError(f"Unrecognized orchard fruit visual: {name}")
        ids.add(int(match[1]))
    for index in sorted(ids):
        yield FruitVisuals(index, tile, visuals[f"background_{index}_apple"], visuals[f"background_{index}_stem"])


def tile_xml(name, fruits):
    model = ET.Element("model", name=name)
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="fruit_visuals")
    for fruit in fruits:
        link.extend(deepcopy((fruit.apple, fruit.stem)))
    return model


def partition_orchard_fruit(world):
    original = world.find("model[@name='orchard_background_apples']")
    if original.find("pose") is not None or original.find("link/pose") is not None:
        raise ValueError("Expected orchard fruit visuals in world coordinates")
    groups = defaultdict(list)
    for fruit in fruit_pairs(original.find("link"), ""):
        x, y, *_ = fruit.socket
        groups[math.floor(x / TILE_WIDTH_M), math.floor(y / TILE_WIDTH_M)].append(fruit)
    world.remove(original)
    for index, cell in enumerate(sorted(groups)):
        world.append(tile_xml(f"{TILE_PREFIX}{index}", groups[cell]))
    plugin = world.find("plugin[@name='orbot_breakable_stems']")
    plugin.set("filename", MANUAL_STEM_PLUGIN)
    ET.SubElement(plugin, "discover_fruit_models").text = "true"


def physical_fruit(template, fruit):
    model = deepcopy(template)
    model.set("name", fruit.name)
    model.find("pose").text = fruit.apple.findtext("pose")
    # The independent trials promoted scenery fruit with the full textured
    # mesh and compliant rigid stem/body template, at the original pose.
    stem_z = float(fruit.stem.findtext("pose").split()[2])
    if not math.isclose(2 * (stem_z - fruit.socket[2]), .04, abs_tol=2.e-5):
        raise ValueError(f"Unexpected original stem length for {fruit.name}")
    return model


def sdf_xml(model):
    document = ET.Element("sdf", version="1.6")
    document.append(model)
    return ET.tostring(document, encoding="unicode")


class LocalFruitActivation:
    def __init__(self, world_path):
        self.trace = world_path.parent / "stem_trace.jsonl"
        world = ET.parse(world_path).find("world")
        self.template = world.find("model[@name='harvest_apple_1']")
        self.tiles = {}
        self.fruits = {}
        self.revision = 0
        self.spawned = set()
        self.tile_current = {}
        for model in world.findall("model"):
            tile = model.get("name")
            if not tile.startswith(TILE_PREFIX):
                continue
            entries = tuple(fruit_pairs(model.find("link"), tile))
            self.tiles[tile] = entries
            for fruit in entries:
                if fruit.index in self.fruits:
                    raise ValueError(f"Duplicate orchard fruit {fruit.index}")
                self.fruits[fruit.index] = fruit
            self.tile_current[tile] = tile
        if not self.tiles:
            raise ValueError("Ordinary picking world has no activatable orchard fruit")
        self.dirty = set()

    def nearby(self, base):
        return [fruit for fruit in self.fruits.values()
                if math.dist(base[:2], fruit.socket[:2]) <= ACTIVATION_RADIUS_M]

    @staticmethod
    def spawn(arm, model):
        request = SpawnEntity.Request(name=model.get("name"), xml=sdf_xml(model), reference_frame="world")
        request.initial_pose.orientation.w = 1.
        result = arm.call("/spawn_entity", SpawnEntity, request, timeout=12.)
        if not result.success:
            raise RuntimeError(result.status_message)

    @staticmethod
    def delete(arm, name):
        result = arm.call("/delete_entity", DeleteEntity, DeleteEntity.Request(name=name), timeout=6.)
        if not result.success:
            raise RuntimeError(result.status_message)

    def replace_tiles(self, arm):
        for tile in sorted(self.dirty):
            old = self.tile_current[tile]
            remaining = [fruit for fruit in self.tiles[tile] if fruit.index not in self.spawned]
            new = None
            if remaining:
                self.revision += 1
                new = f"{tile}_r{self.revision}"
                self.spawn(arm, tile_xml(new, remaining))
            try:
                self.delete(arm, old)
            except (RuntimeError, TimeoutError):
                if new is not None:
                    self.delete(arm, new)
                raise
            self.tile_current[tile] = new
            self.dirty.remove(tile)

    def wait_anchors(self, arm, names):
        pending = set(names)
        if not pending:
            return
        deadline = time.monotonic() + 7.
        if not self.trace.is_file():
            raise RuntimeError("Gazebo's orchard stem trace is missing")
        with self.trace.open() as stream:
            while pending and time.monotonic() < deadline:
                pos = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(pos)
                    rclpy.spin_once(arm, timeout_sec=.04)
                    continue
                row = json.loads(line)
                if row["event"] == "anchored":
                    pending.discard(row["fruit"])
        if pending:
            raise RuntimeError(f"Gazebo did not anchor {len(pending)} nearby apples")

    def activate_near(self, arm, base):
        near = self.nearby(base)
        new = [fruit for fruit in near if fruit.index not in self.spawned]
        for fruit in new:
            self.spawn(arm, physical_fruit(self.template, fruit))
            self.spawned.add(fruit.index)
            self.dirty.add(fruit.tile)
        self.wait_anchors(arm, [fruit.name for fruit in near])
        self.replace_tiles(arm)
        return len(near), len(new)
