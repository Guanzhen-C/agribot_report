"""Screen rehang candidates for the ordinary simulation without giving fruit poses to the controller."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import yaml

from agribot_hil_apple.orchard_rehang import (
    MAX_RELOCATION_M, MIN_CENTER_GAP_M, SCHEMA, STEM_M, apply_rehang, pose,
)
from experiments.apple_vision_rl.paper.mobile_map import Grid


def load(path):
    return json.loads(path.read_text())


def parked_candidates(approaches, grid, footprint):
    for park in [approaches["park"], *approaches.get("alternate_parks", [])]:
        x, y, yaw = park
        # Leave some straight-line room for final approach and imperfect stopping.
        if all(grid.covers_footprint((x + d * math.cos(yaw), y + d * math.sin(yaw), yaw), footprint)
               for d in (-.18, -.09, 0., .09)):
            yield park


def plan(coverage, layouts, verified, tree, grid, footprint):
    positions = {row["site"]: tuple(row["socket_pose"][:3]) for row in coverage}
    missing = {row["site"]: row for row in coverage if row["state"] != "requires_motion_visibility_and_ik"}
    candidates = {}
    keep = [positions[site] for site in verified if site in positions]
    for layout in layouts:
        for row in layout["rows"]:
            site = row["site"]
            if site not in missing or site in verified or not re.fullmatch(r"background_\d+", site):
                continue
            old = positions[site]
            if any(math.dist(old, p) < .20 for p in keep):
                continue
            if row["quality"] != "camera_and_approach" or not math.isclose(row["stem_length_m"], STEM_M):
                continue
            anchor, original = row["branch"], (*old[:2], old[2] + STEM_M)
            if (row["tree"] != missing[site]["tree"] or math.dist(row["old_anchor"], original) > 2.e-5
                    or not .02 <= math.dist(anchor, original) <= MAX_RELOCATION_M):
                continue
            parks = list(parked_candidates(row["approach"], grid, footprint))
            if not parks:
                continue
            candidates.setdefault(site, []).append((len(parks), row["approach"]["score"], row, parks))

    moves = []
    for site, options in sorted(candidates.items(), key=lambda pair: (len(pair[1]), pair[0])):
        for _, _, row, parks in sorted(options, key=lambda o: (o[0], o[1]), reverse=True):
            target = (*row["branch"][:2], row["branch"][2] - STEM_M)
            if (any(math.dist(target, p) < .20 for p in keep) or
                    any(math.dist(target, p) < MIN_CENTER_GAP_M for other, p in positions.items() if other != site)):
                continue
            moves.append(dict(site=site, tree=row["tree"], from_socket=list(positions[site]),
                              branch=row["branch"], screened_parking=parks))
            positions[site] = target
            break
    manifest = dict(schema=SCHEMA, moves=moves)
    apply_rehang(tree, manifest)  # Check the actual paired SDF visuals before exporting.
    unresolved = sorted(missing.keys() - {row["site"] for row in moves})
    manifest["coverage"] = dict(total=len(coverage), originally_without_park=len(missing),
                                now_with_static_candidate=len(moves), still_without_candidate=unresolved)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "coverage", "verified", "map", "nav", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--layout", required=True, type=Path, action="append")
    args = parser.parse_args()
    layouts = [load(p) for p in args.layout]
    source_hash = sha256(args.world.read_bytes()).hexdigest()
    if any(doc["source_world_sha256"] != source_hash for doc in layouts):
        raise ValueError("The candidate layouts are not for this original orchard world")
    verified = {row["site"] for row in load(args.verified)["rows"] if row.get("complete_demos")}
    verified.update(f"background_{i}" for i in (66, 140, 340, 613))
    nav = yaml.safe_load(args.nav.read_text())
    footprint = json.loads(nav["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    manifest = plan(load(args.coverage)["rows"], layouts, verified, ET.parse(args.world).find("world"),
                    Grid.read(args.map), footprint)
    manifest["source_world_sha256"] = source_hash
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["coverage"]))


if __name__ == "__main__":
    main()
