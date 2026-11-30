"""Preserve a measured pair identity across views and single-fruit removals."""

import argparse
from itertools import permutations
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .catalog import file_hash
from .fruit_target import BIND_RADIUS_M, AMBIGUITY_M, LITE6_SHOULDER, RADIAL_APPLE_M, TargetDetector, bind_pair, ordered_pair
from .joint_stations import read, save


ANCHOR_SCHEMA = "measured-optical-pair-v1"


def actual_coordinates(candidates, measured_base):
    q = Rotation.from_quat(measured_base[3:])
    return (q.apply(np.array([c["center_in_base"] for c in candidates]))+measured_base[:3]).tolist()


def reassociate(tracks, candidates, base):
    if len(tracks) != 2 or not np.isfinite(tracks).all():
        raise ValueError("Need two measured, finite track anchors")
    viable = [c for c in candidates if c["coarse_reach"]]
    if len(viable) < 2:
        return None
    world = actual_coordinates(viable, base)
    pairs = []
    for a, b in permutations(range(len(viable)), 2):
        d1, d2 = math.dist(tracks[0], world[a]), math.dist(tracks[1], world[b])
        if max(d1, d2) <= BIND_RADIUS_M:
            pairs.append((d1+d2, a, b, d1, d2))
    if not pairs:
        return None
    pairs.sort()
    if len(pairs) > 1 and pairs[1][0]-pairs[0][0] < AMBIGUITY_M:
        return None
    _, left, right, dl, dr = pairs[0]
    return dict(candidates=[viable[left], viable[right]], errors_m=[dl, dr])


def scene(detector, file):
    with np.load(file, allow_pickle=False) as data:
        candidates, _ = detector.predict(data["rgb"], data["depth_m"], data["camera_in_base"], data["fov"].item(), LITE6_SHOULDER)
        base = data["measured_base"].tolist()
    return candidates, base


def identity(selection, catalogue, base, expected):
    if selection is None:
        return None
    q = Rotation.from_quat(base[3:]).inv()
    centers = {}
    for name in expected:
        socket = catalogue[name]["socket_pose"]
        world = np.asarray(socket[:3])+Rotation.from_euler("xyz", socket[3:]).apply([0., 0., -RADIAL_APPLE_M])
        centers[name] = q.apply(world-base[:3])
    try:
        return [m for m, _ in bind_pair(selection, centers)]
    except ValueError:
        return None


def assess(args):
    survey, removed, protocol = read(args.survey / "summary.json"), read(args.removed / "summary.json"), read(args.protocol)
    sha = file_hash(args.protocol)
    if survey["protocol_sha256"] != sha or read(args.removed / "protocol.json")["protocol_sha256"] != sha:
        raise ValueError("Archived camera captures belong to different registrations")
    path = Path(protocol["catalog"])
    if file_hash(path) != protocol["catalog_sha256"]:
        raise ValueError("Pinned orchard catalogue changed")
    catalogue = {i["site"]: i for i in read(path)["sites"]}
    detector = TargetDetector(Path(protocol["detector"]), "rgbd_counterfactual", protocol["detector_fit_sha256"])
    archive, positives, negatives = {}, [], []
    for row in survey["records"]:
        if "file" not in row:
            continue
        file = args.survey / row["file"]
        if file_hash(file) != row["sha256"]:
            raise ValueError("Archived fixed-view input changed")
        archive[row["id"]] = scene(detector, file)
    for anchor in survey["records"]:
        if not anchor["identity_match"]:
            continue
        expected = anchor["registered_sites"]
        source, source_base = archive[anchor["id"]]
        tracks = actual_coordinates(ordered_pair(source), source_base)
        for query in survey["records"]:
            if (query["tree"] != anchor["tree"] or query["id"] == anchor["id"] or
                    set(query["registered_sites"]) != set(expected) or query["id"] not in archive):
                continue
            candidates, base = archive[query["id"]]
            try:
                default = ordered_pair(candidates)
            except ValueError:
                default = None
            locked = reassociate(tracks, candidates, base)
            positives.append(dict(tree=anchor["tree"], before=anchor["id"], after=query["id"], expected=expected,
                                  stateless=identity(default, catalogue, base, expected),
                                  tracked=identity(None if locked is None else locked["candidates"], catalogue, base, expected),
                                  distance_errors_m=None if locked is None else locked["errors_m"],
                                  moved_m=math.dist(source_base[:2], base[:2]), changed_image_order=query["registered_sites"] != expected))
    for step in removed["records"]:
        if not step["baseline_ready"] or not step["optical_intervention_verified"]:
            continue
        introduced = args.removed / step["file"]
        if file_hash(introduced) != step["sha256"]:
            raise ValueError("Archived removal frame changed")
        source, source_base = scene(detector, args.removed / (step["id"]+"_native.npz"))
        candidates, base = scene(detector, introduced)
        comparison = reassociate(actual_coordinates(ordered_pair(source), source_base), candidates, base)
        negatives.append(dict(id=step["id"], side=step["side"], stateless=step["blind_gate_passed"], tracked=comparison is not None))
    stats = dict(positive_transitions=len(positives), positive_trees=len({r["tree"] for r in positives}),
                 stateless_correct=sum(r["stateless"] == r["expected"] for r in positives),
                 tracked_correct=sum(r["tracked"] == r["expected"] for r in positives),
                 switched_image_order=sum(r["changed_image_order"] for r in positives), negative_interventions=len(negatives),
                 missed_stateless=sum(r["stateless"] for r in negatives), missed_tracked=sum(r["tracked"] for r in negatives))
    save(args.output, dict(stats, positives=positives, negatives=negatives,
         evaluation="Offline same-scene correspondence using only measured poses and model-estimated centers. No actual robot motion."))
    print(json.dumps(stats), flush=True)


def freeze_anchor(args):
    root = args.anchor_run.resolve()
    ledger, manifest = root / "harvest.json", root / "mission.json"
    events = read(ledger)["events"]
    pairs = [event for event in events if event["event"] == "paper_visual_pair_qualified"]
    if len(pairs) != 1:
        raise ValueError("The earlier run needs one measured visual pair before manipulation")
    pair, = pairs
    camera = root / "whole_task/visual_target_frame.npz"
    state = root / "whole_task/raw/step_00.npz"
    with np.load(camera, allow_pickle=False) as frame, np.load(state, allow_pickle=False) as pose:
        stamp = frame["stamp_ns"].item()
        drift_time = pose["depth_stamp_ns"].item()-stamp
        if stamp != pair["frame_stamp_ns"] or not 0 <= drift_time <= 1_500_000_000:
            raise ValueError("The captured pair and base pose are not from the same stationary observation")
        base = pose["base_in_world"].tolist()
    settings = read(manifest)["manifest"]
    save(args.output, dict(schema=ANCHOR_SCHEMA, park=settings["pickup_stops"][0]["park"], source=str(root),
         detector_fit_sha256=settings["paper_chain"]["visual_target"]["fit_sha256"], frame_stamp_ns=stamp,
         first_view_base=base, points_in_map=actual_coordinates(pair["ordered_candidates"], base),
         provenance={str(p): file_hash(p) for p in (ledger, camera, state)},
         scope="Two optical centers in first-view left/right order; no simulated fruit position or ID in points"))


def figure(args):
    diagnostic = read(args.figure)
    demonstration = next((row for row in diagnostic["positives"] if row["changed_image_order"] and
                          row["tracked"] == row["expected"] and row["stateless"] != row["expected"]), None)
    if demonstration is None:
        raise ValueError("No verified example with exchanged image order")
    rows = {row["id"]: row for row in read(args.survey / "summary.json")["records"]}
    views = [rows[demonstration[key]] for key in ("before", "after")]
    colors = ("#37e5db", "#ffba61")
    canvas = Image.new("RGB", (1292, 535), "#f4f6f7")
    art = ImageDraw.Draw(canvas)
    labels = ("A", "B")
    for i, row in enumerate(views):
        path = args.survey / row["file"]
        if file_hash(path) != row["sha256"]:
            raise ValueError("Recorded example image changed")
        with np.load(path, allow_pickle=False) as image:
            panel = Image.fromarray(image["rgb"]).resize((640, 480), getattr(Image, "Resampling", Image).LANCZOS)
        positions = {name: point["uv"] for name, point in zip(row["registered_sites"], row["ordered_candidates"], strict=True)}
        start = 646*i+3
        canvas.paste(panel, (start, 27))
        art.text((start+12, 8), f"View {i+1}: {row['id']} | exact Gazebo RGB-D capture", fill="#19252b")
        for key, name, color in zip(labels, demonstration["tracked"], colors, strict=True):
            u, v = positions[name]
            x, y = start+2*u, 27+2*v
            art.ellipse((x-14, y-14, x+14, y+14), outline=color, width=3)
            art.rounded_rectangle((x+13, y-17, x+34, y+2), radius=2, fill="#162329", outline=color)
            art.text((x+20, y-14), key, fill=color)
    art.text((12, 516), "The two native fruits exchange image sides; the registered 3D target identities do not.", fill="#19252b")
    with args.output.open("xb") as file:
        canvas.save(file, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "survey", "removed", "anchor-run", "figure"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.figure is not None and args.survey is not None and not any((args.anchor_run, args.protocol, args.removed)):
        figure(args)
    elif args.anchor_run is not None and not any((args.protocol, args.survey, args.removed, args.figure)):
        freeze_anchor(args)
    elif args.anchor_run is None and args.figure is None and all((args.protocol, args.survey, args.removed)):
        assess(args)
    else:
        parser.error("Use --figure with --survey, --anchor-run, or the three replay inputs")


if __name__ == "__main__":
    main()
