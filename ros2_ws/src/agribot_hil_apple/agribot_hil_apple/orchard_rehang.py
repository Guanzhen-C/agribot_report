"""Apply approved same-tree fruit relocations before the simulation is started."""

from hashlib import sha256
import json
import math
import re


SCHEMA = "ordinary-orchard-rehang-v1"
MIN_CENTER_GAP_M = .09
MAX_RELOCATION_M = .45
STEM_M = .04


def pose(element):
    values = tuple(map(float, element.findtext("pose").split()))
    if len(values) != 6 or not all(map(math.isfinite, values)):
        raise ValueError("Invalid orchard pose")
    return values


def coordinates(value):
    if (not isinstance(value, list) or len(value) != 3 or
            not all(isinstance(v, (float, int)) and math.isfinite(v) for v in value)):
        raise ValueError("Invalid rehang coordinate")
    return tuple(value)


def apply_rehang(world, manifest):
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported ordinary orchard rehang")
    link = world.find("model[@name='orchard_background_apples']/link")
    if link is None:
        raise ValueError("Expected the original orchard fruit catalog")
    visuals = {node.get("name"): node for node in link.findall("visual")}
    sockets = {name.removesuffix("_apple"): pose(node)[:3] for name, node in visuals.items()
               if name.endswith("_apple")}
    solid = [pose(model)[:3] for model in world.findall("model")
             if re.fullmatch(r"harvest_apple_\d+", model.get("name", ""))]

    edits = {}
    for row in manifest["moves"]:
        site = row["site"]
        if site not in sockets or site in edits or f"{site}_stem" not in visuals:
            raise ValueError(f"Unknown, repeated or missing fruit pair {site}")
        old = coordinates(row["from_socket"])
        anchor = coordinates(row["branch"])
        stem = pose(visuals[f"{site}_stem"])
        original_anchor = (*old[:2], old[2] + STEM_M)
        if (math.dist(old, sockets[site]) > 2.e-5 or
                math.dist(stem[:3], (*old[:2], old[2] + STEM_M / 2)) > 2.e-5 or
                not .02 <= math.dist(anchor, original_anchor) <= MAX_RELOCATION_M):
            raise ValueError(f"Fruit pose or relocation does not match the original: {site}")
        sockets[site] = (*anchor[:2], anchor[2] - STEM_M)
        edits[site] = anchor

    for site in edits:
        center = sockets[site]
        if (any(math.dist(center, other) < MIN_CENTER_GAP_M for other_site, other in sockets.items()
                if other_site != site) or any(math.dist(center, other) < MIN_CENTER_GAP_M for other in solid)):
            raise ValueError(f"Relocated fruit would overlap another apple: {site}")

    for site, anchor in edits.items():
        for role, point in (("apple", sockets[site]), ("stem", (*anchor[:2], anchor[2] - STEM_M / 2))):
            node = visuals[f"{site}_{role}"]
            node.find("pose").text = " ".join(f"{v:.10g}" for v in (*point, *pose(node)[3:]))
    return len(edits)


def load_rehang(world, manifest_path, original_world_path):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("source_world_sha256") != sha256(original_world_path.read_bytes()).hexdigest():
        raise ValueError("Rehang manifest was screened for a different original orchard")
    return apply_rehang(world, manifest)
