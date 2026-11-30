"""Build a fixed, tree-grouped inventory from the actual orchard SDF and source anchors."""

from collections import Counter
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

import yaml

from ..orchard_data import PAPER_OVERVIEW_POSE


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pose(element):
    values = list(map(float, element.findtext("pose").split()))
    if len(values) != 6 or not all(map(math.isfinite, values)):
        raise ValueError("Expected a finite, six-component SDF pose")
    return values


def split_tree(tree, seed):
    bucket = int.from_bytes(hashlib.sha256(f"{seed}:{tree}".encode()).digest()[:4], "big") % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test_unseen_tree"


def read_sites(world, mission, trees, seed):
    anchors = [(index, point) for index, tree in enumerate(trees) for point in tree["anchors"]]
    originals = mission["branch_anchors"]
    background = [(tree, point) for tree, point in anchors
                  if not any(math.dist(point, fixed) < .13 for fixed in originals)]
    fruit_visuals = world.find("model[@name='orchard_background_apples']/link")
    # These visuals are in world coordinates in the baseline. Do not silently ignore a new parent transform.
    if (world.find("model[@name='orchard_background_apples']/pose") is not None or
            fruit_visuals.find("pose") is not None):
        raise ValueError("Background fruit has a transformed parent")
    sites = []

    def add(site, transform, tree, anchor, length):
        sites.append(dict(site=site, tree=tree, split=split_tree(tree, seed),
                          socket_pose=transform, branch_anchor=anchor, stem_m=length))

    visuals = {visual.attrib["name"]: visual for visual in fruit_visuals.findall("visual")}
    expected = {f"background_{index}_{part}" for index in range(len(background)) for part in ("apple", "stem")}
    actual = {name for name in visuals if re.fullmatch(r"background_\d+_(apple|stem)", name)}
    if expected != actual:
        raise ValueError("Rendered background fruit does not match the tree anchor inventory")
    for index, (tree, anchor) in enumerate(background):
        name = f"background_{index}"
        transform = pose(visuals[f"{name}_apple"])
        stem = pose(visuals[f"{name}_stem"])
        length = 2*(stem[2]-transform[2])
        if not (.03 <= length <= .08 and math.dist(stem[:2], transform[:2]) < 1e-5 and
                math.dist([*transform[:2], transform[2]+length], anchor) < 1e-5):
            raise ValueError(f"Rendered stem and source anchor disagree for {name}")
        add(name, transform, tree, anchor, length)

    stems = mission["fruit_socket_to_branch_m"]
    if set(stems) != {model.attrib["name"] for model in world.findall("model")
                      if model.attrib["name"].startswith("harvest_apple_")} or len(stems) != len(originals):
        raise ValueError("Task fruit models and branch anchors disagree")
    for index, anchor in enumerate(originals, start=1):
        name = f"harvest_apple_{index}"
        transform = pose(world.find(f"model[@name='{name}']"))
        length = stems[name]
        if math.dist([*transform[:2], transform[2]+length], anchor) > 1e-5:
            raise ValueError(f"Task fruit moved away from the documented anchor: {name}")
        # The pre-existing HIL targets use authored anchors; map each to its nearest source tree anchor.
        tree, _ = min(anchors, key=lambda item: math.dist(item[1], anchor))
        add(name, transform, tree, anchor, length)
    return sites


def projection(site, park, base_z):
    px, py, pz, *_ = site["socket_pose"]
    x, y, yaw = park
    cx, cy, cz, _, pitch, camera_yaw = PAPER_OVERVIEW_POSE
    c, s = math.cos(yaw), math.sin(yaw)
    tx, ty, tz = c*(px-x)+s*(py-y)-cx, -s*(px-x)+c*(py-y)-cy, pz-.032-base_z-cz
    c, s = math.cos(camera_yaw), math.sin(camera_yaw)
    tx, ty = c*tx+s*ty, -s*tx+c*ty
    c, s = math.cos(pitch), math.sin(pitch)
    tx, tz = c*tx-s*tz, s*tx+c*tz
    if tx <= .05:
        return None
    focal = 320/math.tan(1.25/2)
    u, v = 320-focal*ty/tx, 240-focal*tz/tx
    return (u, v) if 28 <= u <= 612 and 28 <= v <= 452 else None


def near_pose(a, b):
    """Reject small perturbations that would repeat effectively the same parked view."""
    return math.dist(a[:2], b[:2]) < .10 and abs(math.remainder(a[2]-b[2], math.tau)) < .17


def pose_candidates(site, sites, centers, footprint, base_z):
    x, y = site["socket_pose"][:2]
    tree_x, tree_y = centers[site["tree"]]
    toward_trunk = math.atan2(tree_y-y, tree_x-x)
    trees = [(tx, ty) for tx, ty in centers if math.hypot(tx-x, ty-y) < 1.7]
    nearby = sorted((other for other in sites if other["site"] != site["site"] and
                     other["split"] == site["split"] and math.dist(other["socket_pose"][:2], (x, y)) < 1.0),
                    key=lambda other: (other["tree"] != site["tree"],
                                       math.dist(other["socket_pose"][:3], site["socket_pose"][:3])))[:24]
    offsets = ((.48, .16), (.48, -.16), (.55, .11), (.55, -.11), (.40, .20), (.40, -.20),
               (.58, .18), (.58, -.18), (.51, 0.), (.63, .1), (.63, -.1), (.73, .24), (.73, -.24))
    min_x, max_x = min(p[0] for p in footprint), max(p[0] for p in footprint)
    min_y, max_y = min(p[1] for p in footprint), max(p[1] for p in footprint)
    options, solo = [], []
    for angle in sorted(range(-165, 181, 15), key=lambda value: (abs(value), value < 0)):
        yaw = math.remainder(toward_trunk+math.radians(angle), math.tau)
        c, s = math.cos(yaw), math.sin(yaw)
        for i, (forward, lateral) in enumerate(offsets):
            px, py = x-c*forward+s*lateral, y-s*forward-c*lateral
            park = [px, py, yaw]
            # Fast footprint screening only; Gazebo settling and MoveIt remain authoritative.
            if any(min_x-.08 < c*(tx-px)+s*(ty-py) < max_x+.08 and
                   min_y-.08 < -s*(tx-px)+c*(ty-py) < max_y+.08 for tx, ty in trees):
                continue
            uv = projection(site, park, base_z)
            base_score = abs(angle)/90 + .07*i
            solo.append((base_score + (.8 if uv is None else abs(uv[0]-320)/500),
                         dict(park=park, context=None, target_uv=uv)))
            if uv is None:
                continue
            for other in nearby:
                context_uv = projection(other, park, base_z)
                if context_uv is not None and abs(uv[0]-context_uv[0]) >= 44:
                    score = base_score + abs(uv[0]-320)/500
                    options.append((score, dict(park=park, context=other["site"], target_uv=uv,
                                                context_uv=context_uv)))
                    break
    def distinct(ranked, count):
        selected = []
        for _, trial in sorted(ranked, key=lambda item: item[0]):
            if not any(near_pose(trial["park"], prior["park"]) for prior in selected):
                selected.append(trial)
                if len(selected) == count:
                    break
        return selected

    pair, single = distinct(options, 5), distinct(solo, 3)
    return pair[:2] + single[:1] + pair[2:] + single[1:]


def make_catalog(source, anchors_path, wood_cache, seed):
    named = ("world.sdf", "vehicle.sdf", "vehicle.urdf", "rdk/mission.json", "rdk/arm_moveit.yaml",
             "rdk/nav2.yaml", "rdk/map.yaml", "rdk/map.pgm")
    fingerprints = {str(path): file_hash(path) for path in
                    [*(source / name for name in named), anchors_path, wood_cache]}
    world = ET.parse(source / "world.sdf").getroot().find("world")
    mission = json.loads((source / "rdk/mission.json").read_text())
    trees = json.loads(anchors_path.read_text())["trees"]
    nav = yaml.safe_load((source / "rdk/nav2.yaml").read_text())
    footprint = json.loads(nav["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"])
    sites = read_sites(world, mission, trees, seed)
    centers = [tree["tree_center"] for tree in trees]
    for site in sites:
        site["candidates"] = pose_candidates(site, sites, centers, footprint, mission["spawn"][2]-.08)
    # Interleave trees on a sweep, so a small pilot does not see only one tree.
    roster = sorted(sites, key=lambda site: (site["tree"], site["site"]))
    rank = Counter()
    for site in roster:
        site["within_tree"] = rank[site["tree"]]
        rank[site["tree"]] += 1
    roster.sort(key=lambda site: (site["within_tree"], site["tree"]))
    return dict(schema=2, source=str(source), wood_cache=str(wood_cache), seed=seed,
                fingerprints=fingerprints, camera_in_base=PAPER_OVERVIEW_POSE, sites=roster,
                counts=dict(total=len(sites), trees=len(rank), with_candidates=sum(bool(s["candidates"]) for s in sites),
                            with_paired_candidates=sum(any(c["context"] is not None for c in s["candidates"]) for s in sites),
                            by_split=dict(Counter(s["split"] for s in sites))))
