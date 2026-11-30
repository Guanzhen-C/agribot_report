"""Promote existing orchard fruit anchors for isolated training episodes."""

import copy
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import numpy as np


PAPER_OVERVIEW_POSE = (.06, .18, .88, 0., .52, -.28)


def paper_targets(world, mission, sites, wood_bounds):
    """Resolve a target and optional context fruit without lengthening stems."""
    if not 1 <= len(sites) <= 2 or len(set(sites)) != len(sites):
        raise ValueError("Choose a fruit and optionally a different context fruit")
    original_count = len(mission["apples"])
    background = []
    for site in sites:
        original = re.fullmatch(r"harvest_apple_([1-9][0-9]*)", site)
        decorative = re.fullmatch(r"background_(0|[1-9][0-9]*)", site)
        if decorative:
            background.append(int(decorative[1]))
        elif not (original and int(original[1]) <= original_count):
            raise ValueError(f"Unknown paper fruit site: {site}")
    added = dict(zip((f"background_{i}" for i in background),
                     promote_fruit(world, mission, background, wood_bounds), strict=True))
    return [added[site] if site in added else int(site.rsplit("_", 1)[1]) for site in sites]


def promote_fruit(world, mission, indices, wood_bounds, training_stem=None):
    from agribot_hil_apple.fruit_geometry import stem_dimensions

    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate background fruit indices")
    background = world.find("model[@name='orchard_background_apples']/link")
    template = world.find("model[@name='harvest_apple_1']")
    added = []
    for index in indices:
        site = f"background_{index}"
        apple = background.find(f"visual[@name='{site}_apple']")
        stem = background.find(f"visual[@name='{site}_stem']")
        if apple is None or stem is None:
            raise ValueError(f"Unknown physical orchard anchor: {site}")
        transform = list(map(float, apple.findtext("pose").split()))
        if not all(lo <= value <= hi for value, (lo, hi) in zip(transform[:3], wood_bounds, strict=True)):
            raise ValueError(f"{site} is outside the existing MoveIt orchard geometry")
        start = list(map(float, stem.findtext("pose").split()))
        stem_length = 2.*(start[2]-transform[2])
        if not math.isclose(stem_length, mission["fruit_socket_to_branch_m"]["harvest_apple_1"], abs_tol=1e-5):
            raise ValueError(f"{site} does not match the collision-model stem length")
        number = len(mission["apples"]) + 1
        name = f"harvest_apple_{number}"
        featured = copy.deepcopy(template)
        featured.set("name", name)
        if training_stem is not None:
            # Lengthen downward from the original woody attachment point.
            transform[2] += stem_length-training_stem
            stem_length = training_stem
            shape = stem_dimensions(stem_length)
            for tag, element, center_key, length_key in (
                    ("visual", "scanned_stem", "visual_center", "visual_length"),
                    ("collision", "grasp_stem", "collision_center", "collision_length")):
                part = featured.find(f"link/{tag}[@name='{element}']")
                part.find("pose").text = f"0 0 {shape[center_key]} 0 0 0"
                part.find("geometry/cylinder/length").text = str(shape[length_key])
        featured.find("pose").text = " ".join(map(str, transform))
        background.remove(apple)
        background.remove(stem)
        world.append(featured)
        x, y, z = transform[:3]
        mission["apples"].append([x, y, z])
        mission["grasp_targets"].append([x, y, z+.02])
        mission["fruit_socket_to_branch_m"][name] = stem_length
        mission.setdefault("training_fruit_sites", {})[name] = site
        mission.setdefault("training_fruit_stem_m", {})[name] = stem_length
        added.append(number)
    return added


def look_at_pair(mission, pair, park, camera):
    x, y, yaw = park
    cx, cy, cz, roll, _, _ = camera
    points = [mission["grasp_targets"][i-1] for i in pair]
    dx = sum(p[0] for p in points)/len(points)-x
    dy = sum(p[1] for p in points)/len(points)-y
    bx, by = math.cos(yaw)*dx+math.sin(yaw)*dy-cx, -math.sin(yaw)*dx+math.cos(yaw)*dy-cy
    bz = sum(p[2] for p in points)/len(points)-.052-.04-cz
    return (cx, cy, cz, roll, -math.atan2(bz, math.hypot(bx, by)), math.atan2(by, bx))


def local_wood_mesh(world, cache, park, extra_margin=0.):
    wood = world.find("model[@name='orchard_geometry']/link/collision[@name='trunks_collision']")
    uri = urlsplit(wood.findtext("geometry/mesh/uri"))
    if uri.scheme != "file" or uri.netloc or wood.find("pose") is not None or wood.find("geometry/mesh/scale") is not None:
        raise ValueError("Expected the original untransformed orchard wood collision asset")
    source = Path(unquote(uri.path))
    mesh = json.loads(cache.read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != mesh["source_sha256"]:
        raise ValueError("Training mesh does not match the active Gazebo wood collision asset")
    vertices, triangles = np.asarray(mesh["vertices_in_world"]), np.asarray(mesh["triangles"], dtype=int)
    faces = vertices[triangles]
    margin = 1.45+extra_margin
    low, high = np.r_[np.asarray(park[:2])-margin, -.25], np.r_[np.asarray(park[:2])+margin, 1.70]
    chosen = triangles[np.all(faces.max(axis=1) >= low, axis=1) & np.all(faces.min(axis=1) <= high, axis=1)]
    if not len(chosen):
        raise ValueError("No wood collision geometry near the training parking pose")
    indices, compact = np.unique(chosen, return_inverse=True)
    return dict(vertices_in_world=vertices[indices].tolist(), triangles=compact.reshape(-1, 3).tolist())
