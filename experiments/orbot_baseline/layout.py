"""Generate an independent, aisle-facing fruit layout on the original Gazebo orchard.

Run with Blender's background Python for its BVH implementation. The exported
geometry audit is not an observation or input to the harvesting controller.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml


SCHEMA = "orbot-same-tree-aisle-layout-v1"
UP = np.array([0., 0., 1.])
SPACING = .13
FRUIT_RADIUS = .038
GRIP_WIDTH = .031
ANGLES = np.arange(0., 2 * np.pi, np.pi / 8.)
HEADING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros(len(ANGLES))))


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def serial(value):
    return " ".join(f"{x:.9g}" for x in value)


def pose(element):
    return np.asarray(element.findtext("pose").split(), dtype=float)


def mesh_asset(world, label):
    node = world.find(f"model[@name='orchard_geometry']/link/visual[@name='{label}']")
    mesh = node.find("geometry/mesh")
    uri = urlsplit(mesh.findtext("uri"))
    if uri.scheme != "file" or uri.netloc or node.find("pose") is not None or mesh.find("scale") is not None:
        raise ValueError("Expected the original untransformed orchard mesh")
    return Path(unquote(uri.path))


def mesh_data(path, asset):
    doc = read(path)
    if doc["source_sha256"] != digest(asset):
        raise ValueError(f"Geometry cache does not match {asset}")
    return np.asarray(doc["vertices_in_world"]), np.asarray(doc["triangles"], dtype=int)


def bvh(points, triangles):
    return BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)


def tree_surfaces(points, faces, centers):
    duplicates = cKDTree(points).query_pairs(.0001, output_type="ndarray")
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]], duplicates))
    _, groups = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(len(points), len(points))), directed=False)
    found = []
    for label in np.flatnonzero(np.bincount(groups) >= 30):
        cluster = points[groups == label]
        floor = cluster[:, 2].min()
        if floor < .3 and cluster[:, 2].max() > .6:
            found.append((cluster[cluster[:, 2] <= floor + .15, :2].mean(axis=0), label))
    distance, match = cKDTree([f[0] for f in found]).query(centers)
    if len(found) != len(centers) or len(set(match)) != len(centers) or distance.max() > .005:
        raise ValueError("The registered orchard trees no longer match their woody components")
    for index in match:
        group = found[index][1]
        local = faces[groups[faces[:, 0]] == group]
        ids, table = np.unique(local, return_inverse=True)
        xyz = points[ids]
        yield bvh(xyz, table.reshape(-1, 3)), xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)


class Footprint:
    """Use the installed Car0 footprint where the navigation map has coverage."""

    def __init__(self, scenario):
        cfg = yaml.safe_load((scenario / "map.yaml").read_text())
        if cfg["origin"][2] != 0. or cfg["negate"] != 0:
            raise ValueError("This orchard uses a north-aligned normal occupancy map")
        image = np.asarray(Image.open(scenario / cfg["image"]).convert("L"))
        self.res, self.origin = cfg["resolution"], np.asarray(cfg["origin"][:2])
        self.clearance = distance_transform_edt(image >= 255 * (1. - cfg["free_thresh"])) * self.res
        nav = yaml.safe_load((scenario / "nav2.yaml").read_text())
        box = np.asarray(json.loads(nav["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"]))
        lo, hi = box.min(axis=0), box.max(axis=0)
        self.grid = np.array([(x, y) for x in np.linspace(lo[0], hi[0], 12) for y in np.linspace(lo[1], hi[1], 10)])

    def clearance_at(self, origin_xy, forward_xy):
        f = forward_xy
        xy = origin_xy + self.grid @ np.array([[f[0], f[1]], [-f[1], f[0]]])
        col, yi = np.floor((xy - self.origin) / self.res).astype(int).T
        h, w = self.clearance.shape
        if ((col < 0) | (col >= w) | (yi < 0) | (yi >= h)).any():
            return None  # The HIL route map intentionally covers only one part of the rendered orchard.
        return float(self.clearance[h - 1 - yi, col].min())


def distance(surface, p, bound):
    _, _, index, separation = surface.find_nearest(Vector(p), bound)
    return bound if index is None else float(separation)


def open_segment(surface, a, z):
    d = z - a
    length = np.linalg.norm(d)
    _, _, index, _ = surface.ray_cast(Vector(a), Vector(d / length), float(length - .002))
    return index is None


def stowed_arm(urdf):
    joints = {j.attrib["name"]: j for j in ET.parse(urdf).getroot().findall("joint")}
    chain = ["manipulator_mount_joint", *(f"manipulator_joint{i}" for i in range(1, 7)),
             "manipulator_gripper_mount"]
    point, rotation = np.zeros(3), Rotation.identity()
    skeleton = []
    for name in chain:
        joint = joints[name]
        origin = joint.find("origin")
        point = point + rotation.apply(np.fromstring(origin.get("xyz"), sep=" "))
        rotation = rotation * Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
        if name == "manipulator_joint3":
            rotation = rotation * Rotation.from_rotvec(1.57 * np.fromstring(joint.find("axis").get("xyz"), sep=" "))
        skeleton.append(point)
    skeleton.append(point + rotation.apply([0., 0., .081]))
    return np.unique(np.round(np.concatenate([np.linspace(a, b, 1 + max(2, int(np.linalg.norm(a - b) / .028)))
        for a, b in zip(skeleton, skeleton[1:])]), 6), axis=0)


@dataclass
class Fruit:
    name: str
    tree: int
    apple: ET.Element
    stalk: ET.Element | None
    stem_m: float
    original: np.ndarray

    def apply(self, anchor, stem_m):
        current = pose(self.apple)
        current[:3] = anchor - stem_m * UP
        self.apple.find("pose").text = serial(current)
        if self.stalk is not None:
            visual = pose(self.stalk)
            visual[:3] = anchor - .5 * stem_m * UP
            self.stalk.find("pose").text = serial(visual)
            self.stalk.find("geometry/cylinder/length").text = f"{stem_m + .006:.9g}"
        else:
            for role, name, center, length in (
                    ("visual", "scanned_stem", .5 * stem_m, stem_m + .006),
                    ("collision", "grasp_stem", .5 * (stem_m - .005), stem_m - .007)):
                part = self.apple.find(f"link/{role}[@name='{name}']")
                part.find("pose").text = serial((0., 0., center, 0., 0., 0.))
                part.find("geometry/cylinder/length").text = f"{length:.9g}"
        return current[:3]


def inventory(world, mission, catalog):
    refs = [(tree, np.asarray(p)) for tree, item in enumerate(catalog) for p in item["anchors"]]
    index = cKDTree([p for _, p in refs])
    link = world.find("model[@name='orchard_background_apples']/link")
    for visual in link.findall("visual"):
        m = re.fullmatch(r"(background_\d+)_apple", visual.attrib["name"])
        if not m:
            continue
        name = m[1]
        stalk = link.find(f"visual[@name='{name}_stem']")
        socket, midpoint = pose(visual)[:3], pose(stalk)[:3]
        anchor = 2 * midpoint - socket
        gap, loc = index.query(anchor)
        if gap > .002 or np.linalg.norm(anchor[:2] - socket[:2]) > 1.e-5:
            raise ValueError(f"Unknown unpaired source apple: {name}")
        yield Fruit(name, refs[loc][0], visual, stalk, float(anchor[2] - socket[2]), anchor)
    for model in world.findall("model"):
        name = model.attrib["name"]
        if re.fullmatch(r"harvest_apple_\d+", name):
            length = float(mission["fruit_socket_to_branch_m"][name])
            anchor = pose(model)[:3] + length * UP
            _, loc = index.query(anchor)
            yield Fruit(name, refs[loc][0], model, None, length, anchor)


def candidates(surface, lo, hi, originals):
    offered = set()
    probes = [p.original[:2] + [dx, dy] for p in originals for dx in (-.066, -.033, 0., .033, .066)
              for dy in (-.066, -.033, 0., .033, .066)]
    probes += [(x, y) for x in np.arange(lo[0], hi[0] + .020, .042)
               for y in np.arange(lo[1], hi[1] + .020, .042)]
    for x, y in probes:
        hit, normal, _, _ = surface.ray_cast(Vector((float(x), float(y), .40)), Vector(UP), .97)
        if hit is None or normal.z >= -.085 or not .49 <= hit.z <= 1.36:
            continue
        key = tuple(round(float(v), 5) for v in hit)
        if key not in offered:
            offered.add(key)
            yield np.array(key)


def recessed_branches(surface, lo, hi):
    """Search separate branch layers only when the first branch underside is not usable."""
    offered = set()
    for x in np.arange(lo[0], hi[0] + .006, .015):
        for y in np.arange(lo[1], hi[1] + .006, .015):
            for start in (.36, .57, .70, .88, 1.02):
                hit, normal, _, _ = surface.ray_cast(Vector((x, y, start)), Vector(UP), 1.42 - start)
                if hit is None or normal.z > -.04 or not .46 < hit.z < 1.42:
                    continue
                key = tuple(round(float(v), 5) for v in hit)
                if key not in offered:
                    offered.add(key)
                    yield np.array(key)


class Placement:
    def __init__(self, wood, leaves, centers, ground, stow):
        self.wood, self.leaves, self.ground = wood, leaves, ground
        self.trees = cKDTree(centers)
        self.occupied = defaultdict(list)
        self.stow = stow

    def stow_clear(self, park, yaw):
        rotated = Rotation.from_euler("z", yaw).apply(self.stow)
        for vertex in rotated + np.r_[park, .085]:
            if distance(self.wood, vertex, .085) < .072:
                return False
        return True

    def add(self, p):
        self.occupied[tuple(np.floor(p[:2] / SPACING).astype(int))].append(p)

    def separated(self, p, gap=SPACING):
        i, j = np.floor(p[:2] / SPACING).astype(int)
        return all(np.linalg.norm(p - q) >= gap for a in range(i - 1, i + 2) for b in range(j - 1, j + 2)
                   for q in self.occupied[a, b])

    def evaluate(self, anchor, stem, center):
        socket = anchor - stem * UP
        body = socket - .032 * UP
        wood_gap, leaf_gap = (distance(surface, body, .075) for surface in (self.wood, self.leaves))
        if min(wood_gap, leaf_gap) < FRUIT_RADIUS:
            return None
        grasp = socket + min(.018, stem * .45) * UP
        radial = anchor[:2] - center
        radial /= max(1.e-6, np.linalg.norm(radial))
        directions = []
        for out in HEADING[np.argsort(-(HEADING[:, :2] @ radial))]:
            if out[:2] @ radial < -.28:
                continue
            lateral = np.array([-out[1], out[0], 0.])
            # Sample center and both open pads, including the top of the gripper envelope.
            offsets = (np.zeros(3), GRIP_WIDTH * lateral, -GRIP_WIDTH * lateral,
                       .010 * UP + GRIP_WIDTH * lateral, .010 * UP - GRIP_WIDTH * lateral)
            if not all(open_segment(self.wood, grasp + .22 * out + off, grasp + off) for off in offsets):
                continue
            wrist = grasp + .17 * out + .035 * UP
            if not all(open_segment(part, wrist, grasp) for part in (self.wood, self.leaves)):
                continue
            for stand in (.59, .67, .74, .79):
                # Preserve margin to the live detector's shoulder-distance gate.
                if (math.hypot(stand - .252, body[2] - .469) > .565 or
                        math.hypot(stand - .252, grasp[2] - .469) > .605):
                    continue
                park = anchor[:2] + stand * out[:2]
                tree_gap = float(self.trees.query(park)[0])
                if tree_gap < .35:
                    continue
                map_gap = self.ground.clearance_at(park, -out[:2])
                if map_gap is not None and map_gap < .035:
                    continue
                eyes = [np.r_[park, .965] - .06 * out + side * .18 * lateral for side in (-1., 1.)]
                observed = max(sum(all(open_segment(part, eye, endpoint) for part in (self.wood, self.leaves))
                    for endpoint in (body, body + .020 * lateral, body - .020 * lateral)) for eye in eyes)
                if observed < 2:
                    continue
                yaw = math.atan2(-out[1], -out[0])
                if not self.stow_clear(park, yaw):
                    continue
                q = .55 * observed + .85 * min(tree_gap, .95) + .6 * (out[:2] @ radial) - .30 * abs(stand - .64)
                directions.append((q, [*map(float, park), yaw], map_gap, observed))
                break
        if not directions:
            return None
        directions.sort(key=lambda row: -row[0])
        score, park, clearance, rays = directions[0]
        return dict(score=float(score), park=park, map_clearance_m=clearance, clear_body_rays=rays,
                    wood_clearance_m=float(wood_gap), leaf_clearance_m=float(leaf_gap),
                    approach_directions=len(directions), alternate_parks=[row[1] for row in directions[1:]])

    def exposed_body(self, anchor, stem, center, *, flexible=False):
        body = anchor - (stem + .032) * UP
        wood, leaf = (distance(surface, body, .075) for surface in (self.wood, self.leaves))
        if min(wood, leaf) < FRUIT_RADIUS:
            return None
        radial = anchor[:2] - center
        radial /= max(1.e-6, np.linalg.norm(radial))
        bearings = sum(any(all(open_segment(mesh, body + .28 * out + rise * UP, body)
                               for mesh in (self.wood, self.leaves))
                           for rise in ((.018, -.08) if flexible else (.018,)))
                       for out in HEADING if flexible or out[:2] @ radial > -.1)
        if not bearings:
            return None
        return dict(wood_clearance_m=wood, leaf_clearance_m=leaf, open_body_bearings=bearings)


def assign(world, mission, catalog, wood, leaf, meshes, ground, stow):
    centers = np.array([p["tree_center"] for p in catalog])
    bank = defaultdict(list)
    for fruit in inventory(world, mission, catalog):
        bank[fruit.tree].append(fruit)
    place = Placement(wood, leaf, centers, ground, stow)
    rows = []
    for i, (surface, lo, hi) in enumerate(meshes):
        group = sorted(bank[i], key=lambda item: (item.stalk is not None, item.name))
        points = list(candidates(surface, lo, hi, group))
        cache = {}
        for fruit in group:
            stem_m = fruit.stem_m
            ranked = sorted(points, key=lambda p: .9 * abs(p[2] - .80) + .28 * np.linalg.norm(p - fruit.original)
                            - .19 * min(np.linalg.norm(p[:2] - centers[i]), .90))
            measured = []
            for anchor in ranked:
                if np.linalg.norm(fruit.original - anchor) < .045 or not place.separated(anchor):
                    continue
                key = (tuple(anchor), round(fruit.stem_m, 5))
                if key not in cache:
                    cache[key] = place.evaluate(anchor, fruit.stem_m, centers[i])
                check = cache[key]
                if check is not None:
                    score = check["score"] - .7 * abs(anchor[2] - .80) - .12 * np.linalg.norm(anchor - fruit.original)
                    measured.append((score, anchor, check))
                    if len(measured) == 7:
                        break
            if measured:
                _, anchor, approach = max(measured, key=lambda t: t[0])
                quality = "camera_and_approach"
            else:
                fallback = []
                for p in ranked:
                    if np.linalg.norm(fruit.original - p) < .023 or not place.separated(p, .115):
                        continue
                    check = place.exposed_body(p, fruit.stem_m, centers[i])
                    if check is not None:
                        score = .25 * check["open_body_bearings"] - .8 * abs(p[2] - .80)
                        score -= .14 * np.linalg.norm(p - fruit.original)
                        fallback.append((score, p, check))
                        if len(fallback) == 14:
                            break
                if fallback:
                    _, anchor, approach = max(fallback, key=lambda t: t[0])
                    quality = "exposed_branch"
                else:
                    flexible = []
                    for p in ranked:
                        if np.linalg.norm(fruit.original - p) < .016 or not place.separated(p, .108):
                            continue
                        for length in (fruit.stem_m, .050, .060, .070, .078):
                            check = place.exposed_body(p, length, centers[i], flexible=True)
                            if check is not None:
                                score = .18 * check["open_body_bearings"] - .8 * abs(p[2] - .80)
                                score -= .12 * np.linalg.norm(p - fruit.original) + 4. * abs(length - fruit.stem_m)
                                flexible.append((score, p, check, length))
                                break
                        if len(flexible) == 12:
                            break
                    if flexible:
                        _, anchor, approach, stem_m = max(flexible, key=lambda t: t[0])
                        quality = "exposed_branch"
                    else:
                        dense = []
                        for p in recessed_branches(surface, lo, hi):
                            if np.linalg.norm(fruit.original - p) < .017 or not place.separated(p, .096):
                                continue
                            for length in (.034, .040, .048, .056, .064, .072, .078):
                                check = place.exposed_body(p, length, centers[i], flexible=True)
                                if check is not None:
                                    score = .25 * check["open_body_bearings"] - 2.4 * abs(p[2] - .80)
                                    score -= .12 * np.linalg.norm(p - fruit.original) + 4. * abs(length - fruit.stem_m)
                                    dense.append((score, p, check, length))
                                    break
                        if dense:
                            _, anchor, approach, stem_m = max(dense, key=lambda t: t[0])
                            quality = "exposed_branch"
                        else:
                            anchor, approach, quality = fruit.original, None, "retained_original"
            place.add(anchor)
            socket = fruit.apply(anchor, stem_m)
            if fruit.stalk is None:
                number = int(fruit.name.rsplit("_", 1)[1]) - 1
                mission["apples"][number] = socket.tolist()
                mission["branch_anchors"][number] = anchor.tolist()
                mission["grasp_targets"][number] = (socket + .020 * UP).tolist()
                mission["fruit_socket_to_branch_m"][fruit.name] = stem_m
            else:
                mission.setdefault("orbot_background_stems_m", {})[fruit.name] = stem_m
            rows.append(dict(site=fruit.name, tree=i, old_anchor=fruit.original.tolist(), branch=anchor.tolist(),
                             stem_length_m=stem_m, moved=quality != "retained_original", quality=quality,
                             approach=approach))
        if (i + 1) % 50 == 0:
            print(f"LAYOUT trees={i + 1} fruit={len(rows)} moved={sum(r['moved'] for r in rows)}", flush=True)
    return rows


def run(args):
    src, dst = args.source, args.output
    doc = ET.parse(src / "world.sdf")
    orchard = doc.find("world")
    mission = read(src / "rdk/mission.json")
    catalog = read(args.catalog)["trees"]
    wood_asset, leaf_asset = (mesh_asset(orchard, role) for role in ("trunks", "leaves"))
    wp, wf = mesh_data(args.wood, wood_asset)
    lp, lf = mesh_data(args.canopy, leaf_asset)
    meshes = tree_surfaces(wp, wf, [p["tree_center"] for p in catalog])
    rows = assign(orchard, mission, catalog, bvh(wp, wf), bvh(lp, lf), meshes, Footprint(src / "rdk"),
                  stowed_arm(src / "vehicle.urdf"))
    body = np.asarray([row["branch"] - (row["stem_length_m"] + .032) * UP for row in rows])
    nearest = float(cKDTree(body).query(body, k=2)[0][:, 1].min())
    if nearest < 2 * FRUIT_RADIUS:
        raise ValueError(f"Apple bodies may overlap in the exported layout: minimum gap {nearest:.3f} m")
    dst.mkdir(parents=True, exist_ok=False)
    (dst / "rdk").mkdir()
    for entry in src.iterdir():
        if entry.name not in {"world.sdf", "rdk"}:
            (dst / entry.name).symlink_to(entry.resolve())
    for entry in (src / "rdk").iterdir():
        if entry.name != "mission.json":
            (dst / "rdk" / entry.name).symlink_to(entry.resolve())
    doc.write(dst / "world.sdf", encoding="utf-8")
    (dst / "rdk/mission.json").write_text(json.dumps(mission, indent=2) + "\n")
    counts = dict(apples=len(rows), trees=len({r["tree"] for r in rows}), moved=sum(r["moved"] for r in rows),
                  minimum_body_center_distance_m=nearest,
                  quality=dict(Counter(r["quality"] for r in rows)), map_checked=sum(
                      r["quality"] == "camera_and_approach" and r["approach"]["map_clearance_m"] is not None for r in rows))
    report = dict(schema=SCHEMA, source=str(src), source_world_sha256=digest(src / "world.sdf"),
                  world_sha256=digest(dst / "world.sdf"), counts=counts, rows=rows,
                  scope="Same-tree physical branch attachment and analytic gripper / camera screening. "
                        "Park hints are simulation staging metadata, never passed to the fruit detector. "
                        "Geometry screening is not a physical harvest success claim.")
    (dst / "layout.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "output", "catalog", "wood", "canopy"):
        parser.add_argument(f"--{field}", type=lambda v: Path(v).resolve(), required=True)
    run(parser.parse_args(sys.argv[sys.argv.index("--") + 1:]))
