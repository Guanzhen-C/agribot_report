"""Audit frozen front/arm checks and prepare bounded exact-planner batches."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_cross_stage_assay as assay
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_confirmation_qualification import FIXED_RULE, LAYOUTS, SCHEMA


SHARD_SCHEMA = "locked-two-park-exact-arm-batch-v65"


def check_front(row, station, items, inputs):
    from .broad_wrist_cohort import visible_prompt
    from .mobile_harvest_search import canopy_point

    if len(row["profiles"]) != 5:
        raise ValueError("Expected the nominal and four frozen residual exposures")
    states = []
    for i, (item, base) in enumerate(zip(row["profiles"], station["bases"], strict=True)):
        state = item["status"]
        if item["profile"] != i or state not in {"missing_frame", "unpromptable", "captured"}:
            raise ValueError("Original front profile order or status changed")
        states.append(state)
        if state == "missing_frame":
            continue
        path = item["front_path"]
        if inputs.get(path) != item["front_sha256"]:
            raise ValueError("The camera receipt is not signed in the original capture")
        with np.load(path, allow_pickle=False) as obs:
            measured = obs["measured_base"]
            rgb_stamp, depth_stamp = (int(obs[key]) for key in ("rgb_stamp_ns", "depth_stamp_ns"))
            if (not np.allclose(measured, base, atol=1e-5, rtol=0) or
                    min(rgb_stamp, depth_stamp) <= 0 or abs(rgb_stamp-depth_stamp) > 1_000_000):
                raise ValueError("Original front image is not at the locked pose")
            cue = visible_prompt(obs["rgb"], obs["depth_m"], obs["camera_in_base"], float(obs["fov"]),
                                 canopy_point(items[row["site"]], measured))
        if ((cue is not None) != (state == "captured") or
                (cue is not None and (list(cue[0]) != item["pixel"] or
                 not np.allclose(cue[1], item["cue"], atol=1e-8, rtol=0)))):
            raise ValueError("Front receipt does not reproduce from the original frame")
    return states


def check_arm(proof, tree, site, station):
    nominal = proof["whole_nominal"]
    chosen = nominal["selected"]
    if ((nominal["tree"], nominal["site"], nominal["stations"]) != (tree, site, [station]) or
            (chosen is not None and chosen["station"] != station)):
        raise ValueError("Arm receipt is not for the original target and park")
    actions = [] if chosen is None else chosen["actions"]
    expected = [Rotation.from_quat(station["base"][3:]).apply(a["approach_direction_in_base"]) for a in actions]
    directions, rechecks = proof["nominal_world_directions"], proof["arrival_rechecks"]
    if len(directions) != len(expected) or not np.allclose(directions, expected, atol=1e-9, rtol=0):
        raise ValueError("Arm direction differs from the exact nominal action")
    pair = assay.common_actions(directions)
    common = set(range(len(directions))) if pair else set()
    if len(rechecks) != (len(station["bases"])-1 if pair else 0):
        raise ValueError("Wrong number of residual pose checks")
    for result in rechecks:
        valid = set(result["valid"])
        if not valid <= set(range(len(directions))):
            raise ValueError("An arrival check changed the nominal direction menu")
        common &= valid
    if sorted(common) != proof["common_direction_ids"]:
        raise ValueError("The reported set of common directions did not reproduce")
    return dict(nominal_arm_pair=pair, robust_arm_pair=assay.common_actions([directions[i] for i in sorted(common)]),
                nominal_actions=len(directions), common_directions=sorted(common))


def assess(root, output, shards):
    protocol_path = root/"protocol.json"
    protocol = read(protocol_path)
    if protocol["schema"] != SCHEMA:
        raise ValueError("Expected the frozen common confirmation course")
    inputs = protocol["inputs"] | fingerprints([protocol_path, Path(__file__)])
    require_hashes(inputs)
    batches = {label: [] for label in LAYOUTS}
    parks, counts = {}, {}
    for directory in shards:
        spec_path = directory/"nominations.json"
        spec = read(spec_path)
        info = spec["locked_arm_batch"]
        label = info["layout"]
        if info["schema"] != SHARD_SCHEMA or info["qualification"] != str(root):
            raise ValueError("An arm batch belongs to a different confirmation course")
        assay.ledger(directory)
        batches[label].append((directory/"arm", {tag for row in spec["rows"] for tag in row["parks"]}))
        inputs |= fingerprints([spec_path])
    for label in LAYOUTS:
        original = Path(protocol["checks"][label])
        cfg, cat, signed = assay.ledger(original)
        front_path = original/"front"/"observed.json"
        front = read(front_path)
        require_hashes(front["inputs"])
        inputs |= signed | cat["fingerprints"] | front["inputs"] | fingerprints([front_path])
        items = {r["site"]: r for r in cat["sites"]}
        tags = {tag for row in cfg["rows"] for tag in row["parks"]}
        if set(front["rows"]) != tags:
            raise ValueError("Front capture changed the set of preassigned parks")
        origins = [(original/"arm", tags), *batches[label]]
        if any(not subset <= tags for _, subset in origins):
            raise ValueError("An arm batch added a park")
        for row in cfg["rows"]:
            tree, site = row["tree"], row["site"]
            for tag, station in row["parks"].items():
                obs = front["rows"][tag]
                if tag in parks or (obs["tree"], obs["site"]) != (tree, site):
                    raise ValueError("Park identity changed")
                states = check_front(obs, station, items, front["inputs"])
                receipts = [where/f"{tag}.json" for where, subset in origins if tag in subset and
                            (where/f"{tag}.json").is_file()]
                if len(receipts) > 1:
                    raise ValueError("Two arm outcomes exist for the same locked park")
                arm, receipt = None, None
                if receipts:
                    receipt, = receipts
                    arm = check_arm(read(receipt), tree, site, station)
                    inputs |= fingerprints([receipt])
                all_front = all(s == "captured" for s in states)
                status = ("front_not_ready" if not all_front else
                          "pending_arm" if arm is None else
                          "qualified" if arm["robust_arm_pair"] else "arm_not_ready")
                parks[tag] = dict(layout=label, tree=tree, site=site, all_front=all_front, front_status=states,
                                  arm=arm, receipt=str(receipt) if receipt else None, status=status)
        here = [r for r in parks.values() if r["layout"] == label]
        counts[label] = dict(trees=len(cfg["rows"]), parks=len(here),
                             front=Counter(s for r in here for s in r["front_status"]),
                             arm_receipts=sum(r["arm"] is not None for r in here),
                             status=Counter(r["status"] for r in here),
                             qualified_trees=sorted({r["tree"] for r in here if r["status"] == "qualified"}))
    save(output, dict(inputs=inputs, qualification=str(root), counts=counts, parks=parks,
                      scope="Common pre-policy qualification with no replacement; arm is not required to "
                            "reject a park already rejected by its upstream front criterion. "
                            "No driven run, independent contact result, or model fitting."))
    print(json.dumps(counts), flush=True)


def prepare(progress, layout, output, limit):
    report = read(progress)
    require_hashes(report["inputs"])
    root = Path(report["qualification"])
    original = Path(read(root/"protocol.json")["checks"][layout])
    cfg, _, signed = assay.ledger(original)
    if limit < 1:
        raise ValueError("Limit must be positive")
    tags = [tag for tag, p in report["parks"].items() if p["layout"] == layout and p["status"] == "pending_arm"][:limit]
    if not tags:
        raise ValueError("No camera-ready unexamined park remains")
    rows = []
    for row in cfg["rows"]:
        selection = [tag for tag in row["selected"][FIXED_RULE] if tag in tags]
        if selection:
            rows.append(row | dict(parks={tag: row["parks"][tag] for tag in selection},
                                   selected={m: selection if m == FIXED_RULE else [] for m in cfg["policies"]}))
    output.mkdir(parents=True, exist_ok=False)
    save(output/"nominations.json", cfg | dict(rows=rows, inputs=signed | cfg["inputs"] |
         fingerprints([progress, root/"protocol.json", Path(__file__)]),
         locked_arm_batch=dict(schema=SHARD_SCHEMA, layout=layout, qualification=str(root))))
    print(json.dumps(dict(layout=layout, locked_parks=tags)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_subparsers(dest="command", required=True)
    path = lambda s: Path(s).resolve()
    audit = p.add_parser("assess")
    audit.add_argument("--root", required=True, type=path)
    audit.add_argument("--output", required=True, type=path)
    audit.add_argument("--shard", action="append", type=path, default=[])
    shard = p.add_parser("prepare")
    shard.add_argument("--progress", required=True, type=path)
    shard.add_argument("--layout", choices=LAYOUTS, required=True)
    shard.add_argument("--root", required=True, type=path)
    shard.add_argument("--limit", default=4, type=int)
    run = p.add_parser("arm")
    run.add_argument("--root", required=True, type=path)
    a = parser.parse_args()
    if a.command == "assess":
        assess(a.root, a.output, a.shard)
    elif a.command == "prepare":
        prepare(a.progress, a.layout, a.root, a.limit)
    else:
        if read(a.root/"nominations.json").get("locked_arm_batch", {}).get("schema") != SHARD_SCHEMA:
            raise ValueError("Expected a prepared exact-planner batch")
        assay.arm(a.root)
