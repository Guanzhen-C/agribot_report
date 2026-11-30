"""Independently check the exported SDF against the original orchard and branch meshes."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import (FRUIT_RADIUS, UP, bvh, digest, distance, inventory, mesh_asset, mesh_data, pose,
                    read, tree_surfaces)


def non_fruit(world):
    return [ET.tostring(node) for node in world if not (node.tag == "model" and
            (node.get("name", "").startswith("harvest_apple_") or node.get("name") == "orchard_background_apples"))]


def inspect(layout, catalog_path, wood_path, canopy_path):
    checks = read(layout)
    source, variant = Path(checks["source"]), layout.parent
    for directory, key in ((source, "source_world_sha256"), (variant, "world_sha256")):
        if digest(directory / "world.sdf") != checks[key]:
            raise ValueError("World does not match its recorded source or variant hash")
    original, world = (ET.parse(p / "world.sdf").find("world") for p in (source, variant))
    if non_fruit(original) != non_fruit(world):
        raise ValueError("Non-fruit elements changed in the scene")
    old_mission, mission = (read(p / "rdk/mission.json") for p in (source, variant))
    if (old_mission["fixed_route_points"] != mission["fixed_route_points"] or
            digest(source / "rdk/map.pgm") != digest(variant / "rdk/map.pgm")):
        raise ValueError("The original map and fixed route must remain unchanged")
    catalog = read(catalog_path)["trees"]
    original_ids = {f.name: f.tree for f in inventory(original, old_mission, catalog)}
    rows = {r["site"]: r for r in checks["rows"]}
    if original_ids != {name: r["tree"] for name, r in rows.items()}:
        raise ValueError("Fruit counts or tree assignments changed")
    wp, wf = mesh_data(wood_path, mesh_asset(world, "trunks"))
    lp, lf = mesh_data(canopy_path, mesh_asset(world, "leaves"))
    solid = bvh(wp, wf), bvh(lp, lf)
    surfaces = list(tree_surfaces(wp, wf, [x["tree_center"] for x in catalog]))
    background = world.find("model[@name='orchard_background_apples']/link")
    bodies = []
    for name, row in rows.items():
        shadow = name.startswith("background_")
        apple = background.find(f"visual[@name='{name}_apple']") if shadow else world.find(f"model[@name='{name}']")
        stem = (background.find(f"visual[@name='{name}_stem']") if shadow else
                apple.find("link/visual[@name='scanned_stem']"))
        socket, length, branch = pose(apple)[:3], row["stem_length_m"], np.array(row["branch"])
        support = surfaces[row["tree"]][0]
        midpoint = pose(stem)[:3] + (0. if shadow else socket)
        span = float(stem.findtext("geometry/cylinder/length"))
        if (np.linalg.norm(midpoint + .5 * length * UP - branch) > .0001 or
                abs(span - length - .006) > .0001 or
                np.linalg.norm(socket + length * UP - branch) > .0001 or distance(support, branch, .02) > .0001):
            raise ValueError(f"Stalk of {name} is not connected to its recorded woody branch")
        body = socket - .032 * UP
        if any(distance(mesh, body, .075) < FRUIT_RADIUS - .0001 for mesh in solid):
            raise ValueError(f"Fruit {name} intersects the orchard geometry")
        bodies.append(body)
    near = cKDTree(bodies).query(bodies, k=2)[0][:, 1].min()
    if near < 2. * FRUIT_RADIUS:
        raise ValueError("Fruit bodies overlap")
    print(f"LAYOUT_AUDIT passed for {len(rows)} apples on {len(Counter(original_ids.values()))} original trees; "
          f"minimum fruit center gap {near:.3f} m; original map and route unchanged", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("layout", "catalog", "wood", "canopy"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    a = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    inspect(a.layout, a.catalog, a.wood, a.canopy)
