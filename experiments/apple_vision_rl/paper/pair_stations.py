"""Freeze shared stops for left/right instructions before seeing arm or camera outcomes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
import json
import math
from pathlib import Path

import yaml

from .catalog import file_hash, near_pose, projection
from .fruit_target import FAR_SHOULDER_M, LITE6_SHOULDER, NEAR_SHOULDER_M, RADIAL_APPLE_M
from .joint_stations import BASE_Z, WOOD_BAND, digest, ranked_stops, read, save
from .mobile_map import Grid


SCHEMA = "same-stop-left-right-instructions-v1"
MIN_PIXEL_SPAN = 52  # Native 640-pixel mounted image.
HEIGHT_RANGE = (.48, .85)
PAIR_RANGE = (.10, .59)


def shoulder_range(item, stop):
    tx, ty, z = item["socket_pose"][:3]
    x, y, angle = stop["park"]
    c, s = math.cos(angle), math.sin(angle)
    offset = [c*(tx-x)+s*(ty-y), -s*(tx-x)+c*(ty-y), z-BASE_Z-RADIAL_APPLE_M]
    return math.dist(offset, LITE6_SHOULDER)


def projected_pair(items, stop):
    pixels = [projection(item, stop["park"], BASE_Z) for item in items]
    if None in pixels or abs(pixels[0][0]-pixels[1][0]) < MIN_PIXEL_SPAN:
        return None
    distances = [shoulder_range(item, stop) for item in items]
    if any(not NEAR_SHOULDER_M <= distance <= FAR_SHOULDER_M for distance in distances):
        return None
    left, right = sorted(zip(pixels, items, strict=True), key=lambda p: p[0][0])
    rank = max(abs(distance-.34) for distance in distances)+.0007*max(abs(p[0]-320) for p in pixels)
    return dict(sites=[left[1]["site"], right[1]["site"]], projected_pixels=[left[0], right[0]],
                shoulder_distances_m=distances, pair_rank=rank)


def options(items, grid, footprint, limit):
    candidates = {item["site"]: ranked_stops(item, grid, footprint)[0] for item in items}
    pool, seen = [], set()
    for a, b in combinations(items, 2):
        span = math.dist(a["socket_pose"][:3], b["socket_pose"][:3])
        if not PAIR_RANGE[0] <= span <= PAIR_RANGE[1]:
            continue
        for row in candidates[a["site"]]+candidates[b["site"]]:
            key = (a["site"], b["site"], *row["park"])
            if key in seen:
                continue
            seen.add(key)
            pair = projected_pair((a, b), row)
            if pair is not None:
                pool.append(row | pair)
    selected = []
    for row in sorted(pool, key=lambda r: (not r["route_clear"], r["pair_rank"], r["sites"], r["park"])):
        if not any(near_pose(row["park"], old["park"]) and row["sites"] == old["sites"] for old in selected):
            selected.append(row)
            if len(selected) >= limit:
                break
    return selected, len(pool)


def freeze(args):
    catalog = read(args.catalog)
    csha = file_hash(args.catalog)
    for path, sha in catalog["fingerprints"].items():
        if file_hash(Path(path)) != sha:
            raise ValueError(f"Pinned orchard input changed: {path}")
    prior = read(args.prior)
    detector = read(args.detector / "corpus.json")
    detected_fit = read(args.detector / "fit.json")
    if (prior["catalog_sha256"], detector["provenance"]["catalog_sha256"], detected_fit["corpus_sha256"]) != (
            csha, csha, file_hash(args.detector / "corpus.json")):
        raise ValueError("Previous protocols must refer to this orchard and detector")
    known = set(prior["excluded_trees"]) | {job["tree"] for job in prior["jobs"]}
    seen = {t for fold in ("train", "validation") for row in detector["scenes"][fold] for t in row["labelled_trees"]}
    adapter = read(args.adapter.parent / "adaptation.json")
    learned = set(adapter["training_fruit"]) | set(adapter["holdout_fruit"])
    known.update(row["tree"] for row in catalog["sites"] if row["site"] in learned)
    cohorts = defaultdict(list)
    for item in catalog["sites"]:
        if item["tree"] not in known and HEIGHT_RANGE[0] <= item["socket_pose"][2] <= HEIGHT_RANGE[1]:
            cohorts[item["tree"]].append(item)
    available = {tree: rows for tree, rows in cohorts.items() if len(rows) >= 2}
    fresh = sorted(set(available)-seen, key=lambda tree: digest(args.seed, "pair-unseen", tree))
    familiar = sorted(set(available)&seen, key=lambda tree: digest(args.seed, "pair-known", tree))[:args.background_count]
    order = fresh+familiar
    source = Path(catalog["source"])
    raster = Grid.read(args.full_map)
    crop = raster.verify_parent(Grid.read(source / "rdk/map.yaml"))
    wood = read(Path(catalog["wood_cache"]))
    pixels, overlay = raster.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)
    grid = replace(raster, pixels=pixels)
    nav = yaml.safe_load((source / "rdk/nav2.yaml").read_text())
    footprint = json.loads(nav["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    args.output.mkdir(parents=True, exist_ok=False)
    series = dict(schema=SCHEMA, catalog=str(args.catalog.resolve()), catalog_sha256=csha,
                  map=str(raster.path), map_sha=[file_hash(raster.path), file_hash(raster.image_path)], native_crop=crop,
                  wood_projection=overlay, prior_sha256=file_hash(args.prior), detector=str(args.detector.resolve()),
                  detector_fit_sha256=file_hash(args.detector / "fit.json"), adapter=str(args.adapter.resolve()),
                  adapter_sha256=file_hash(args.adapter), seed=args.seed, registered_tree_order=order, excluded_trees=sorted(known),
                  detector_seen_trees=sorted(seen), pose_cap=args.poses, separation_pixels=MIN_PIXEL_SPAN,
                  target_rule="Left/right refer to increasing mounted image u among the two registered reachable fruit candidates.")
    save(args.output / "roster.json", series)
    jobs = []
    for tree in order:
        proposals, total = options(available[tree], grid, footprint, args.poses)
        jobs.append(dict(tree=tree, stratum="new_to_both_models" if tree in fresh else "new_to_vla_only",
                         proposals=proposals, geometrically_accepted=total))
    save(args.output / "protocol.json", series | dict(jobs=jobs))
    summary = dict(registered=len(jobs), optical_unseen=len(fresh), optical_seen=len(familiar),
                   cases=dict(Counter((j["stratum"]+"/"+(
                       "forward" if any(r["route_clear"] for r in j["proposals"]) else "parked_only" if j["proposals"] else "no_plan"))
                       for j in jobs)), all_stop_proposals=sum(j["geometrically_accepted"] for j in jobs))
    save(args.output / "geometry.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("catalog", "full-map", "prior", "detector", "adapter", "output"):
        parser.add_argument("--"+item, type=Path, required=True)
    parser.add_argument("--poses", type=int, default=3)
    parser.add_argument("--background-count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=81011)
    args = parser.parse_args()
    if not 1 <= args.poses <= 6 or not 0 <= args.background_count <= 120:
        parser.error("Invalid pose or background cohort budget")
    freeze(args)


if __name__ == "__main__":
    main()
