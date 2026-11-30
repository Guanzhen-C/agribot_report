"""Register new camera viewpoints at training-only fruit with genuine prior custody."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import yaml

from . import orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid


PARK_VARIANTS = ((.035, .052, -.10), (-.035, -.052, .10), (.055, -.041, -.08), (-.055, .041, .08))


def register(a):
    protocol = a.source / "protocol.json"
    cfg, manifest = read(protocol), read(a.manifest)
    if cfg["schema"] != batch.SCHEMA or not cfg.get("fixture"):
        raise ValueError("Use the original fixed orchard campaign")
    pins = cfg["inputs"] | fingerprints([protocol, a.manifest, a.map, a.wood, Path(__file__)])
    require_hashes(pins)
    grid = Grid.read(a.map)
    wood = read(a.wood)
    ground = replace(grid, pixels=grid.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)[0])
    nav = Path(cfg["source"]) / "rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    held = set(cfg["excluded"]) | {row["tree"] for row in manifest["rows"] if row["split"] != "train"}
    eligible = {row["tree"] for row in manifest["rows"] if row["split"] == "train"} - held
    pins |= fingerprints([nav, grid.image_path])
    cases = []
    for case in cfg["tasks"]:
        if case["tree"] not in eligible or any(case["offset"]):
            continue
        receipt = a.source / "results" / (case["key"] + ".json")
        result = read(receipt)
        if result["case"] != case:
            raise ValueError("Source receipt differs from its original registered fruit and pose")
        if not result["verified"]:
            continue
        proof = Path(result["verified"])
        if result["exit"] or proof != a.source / "trials" / case["key"] / "verified_stow_to_tray.json":
            raise ValueError("Require a successful original episode from this campaign")
        accepted = read(proof)
        if any(accepted[key] != case[key] for key in ("site", "tree", "park")) or accepted["complete_route"]:
            raise ValueError("Incorrect original fruit, original pose or episode type")
        require_hashes(accepted["signed"])
        pins |= fingerprints([receipt, proof])
        offsets = (d for d in PARK_VARIANTS if all(
            surface.covers_footprint(batch.offset(case["park"], d), footprint) for surface in (grid, ground)
        ))
        for delta in list(offsets)[:2]:
            new_case = case | dict(park=batch.offset(case["park"], delta), offset=list(delta),
                                   source_custody_proof=str(proof))
            cases.append(new_case | {"key": f"{len(cases)+1:03d}_{case['site']}"})
    if not cases:
        raise ValueError("No new training-only viewpoint passes the original footprint checks")
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "protocol.json", cfg | dict(inputs=pins, tasks=cases, excluded=sorted(held),
        scope="Same original fruit at another parking pose. Footprint checks are not proof of working arm custody."))
    print(json.dumps(dict(park_variants=len(cases), original_training_fruit=len({row["site"] for row in cases}))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "manifest", "map", "wood", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    register(p.parse_args())
