"""Isolate spawn height for the one observation park that never obtained valid rest."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_observation_development_bank as source
from . import orchard_terrain_spawn_diagnostic as terrain
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "parked-observation-z-only-reissue-v145"
PARK = "t53007_001"
REST_VETO = "Vehicle must be stopped before manipulating; settling timed out"


def measurements(world):
    doc = ET.parse(world)
    vehicle = doc.find("world/model[@name='hil_ackermann']")
    node = vehicle.find("pose")
    xyz_rpy = list(map(float, node.text.split()))
    ground, gaps = terrain.wheel_clearance(world, vehicle, xyz_rpy)
    return dict(before=xyz_rpy, z_m=terrain.corrected_height(gaps), ground=str(ground), gaps=gaps), doc, node


def freeze(original, out):
    plan = source.verify(original)
    jobs = [j for j in plan["jobs"] if j["park_id"] == PARK]
    if len(jobs) != 2:
        raise ValueError("Do not replace another station or add a new fruit")
    inputs = plan["inputs"] | fingerprints([original / "seal.json", original / "protocol.json", Path(__file__),
                                             Path(terrain.__file__)])
    correction = {}
    for j in jobs:
        ledger = original / "attempts" / (j["id"] + ".json")
        run = read(ledger)
        log = original / (j["id"] + ".log")
        world = original / j["id"] / "scene/world.sdf"
        if (run["job"] != j or run["code"] == 0 or run["receipts"] or REST_VETO not in log.read_text() or
                "manipulation_settle_timeout" not in log.read_text()):
            raise ValueError("Require the exact prior pre-close rest failure; never replace a measured close")
        require_hashes(run["inputs"])
        data, _, _ = measurements(world)
        if not (.045 <= data["before"][2]-data["z_m"] <= .13 and
                min(r["drop_m"] for r in data["gaps"]) >= .07):
            raise ValueError("The recorded prior scene does not qualify for an isolated altitude correction")
        inputs |= run["inputs"] | fingerprints([ledger, Path(data["ground"])])
        correction[j["id"]] = data
    require_hashes(inputs)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "protocol.json", plan | dict(inputs=inputs, jobs=jobs, groups=dict(train=[53007]), reissue=SCHEMA,
         original=str(original), correction=correction, scope="Z-only diagnostic at the same simulated research park. "
         "Original two blocked assignments are retained; no new grasp before the unchanged rest guard."))
    save(out / "seal.json", dict(schema=SCHEMA, inputs=fingerprints([out / "protocol.json"])))
    print(json.dumps(dict(prior_jobs=len(jobs), spawn_z_m=[v["z_m"] for v in correction.values()])), flush=True)


def verify(root):
    seal = read(root / "seal.json")
    require_hashes(seal["inputs"])
    cfg = read(root / "protocol.json")
    if (seal["schema"] != SCHEMA or cfg["reissue"] != SCHEMA or len(cfg["jobs"]) != 2 or
            any(j["park_id"] != PARK for j in cfg["jobs"])):
        raise ValueError("Only the fixed isolated pre-motion reissue is authorized")
    require_hashes(cfg["inputs"])
    return cfg


def worker(cfg, ident, out):
    import full_local

    previous = full_local.prepare

    def private_prepare(source_scene, scene, *args, **kwargs):
        m = previous(source_scene, scene, *args, **kwargs)
        world = scene / "world.sdf"
        if world.is_symlink() or world.resolve().parent != scene.resolve() or m["can_required_for_motion"] or m["hpm6750_enabled"]:
            raise ValueError("Adjust only the generated private loopback scene")
        seen, doc, node = measurements(world)
        if seen != cfg["correction"][ident]:
            raise ValueError("Only Z may change at the original parked pose")
        after = seen["before"].copy()
        after[2] = seen["z_m"]
        node.text = " ".join(map(str, after))
        doc.write(world, encoding="utf-8", xml_declaration=True)
        save(out / "spawn_height.json", seen | dict(after=after, schema=SCHEMA))
        return m

    with patch.object(full_local, "prepare", private_prepare):
        source.worker(cfg, ident, out)


def audit(root, cfg):
    for j in cfg["jobs"]:
        path = root / j["id"] / "scene/world.sdf"
        if path.is_file():
            live, _, _ = measurements(path)
            before = cfg["correction"][j["id"]]
            witness = read(root / j["id"] / "spawn_height.json")
            expected = before["before"].copy()
            expected[2] = before["z_m"]
            if live["before"] != expected or witness != before | dict(after=expected, schema=SCHEMA):
                raise ValueError("The original plant, wheel support and isolated Z correction cannot be substituted")
    source.audit(root, cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "original", "output"):
        p.add_argument("--" + k, type=lambda v: Path(v).resolve(), required=k == "root")
    p.add_argument("--job")
    a = p.parse_args()
    with sealed_hash_session():
        if a.command == "freeze":
            freeze(a.original, a.root)
        else:
            source.PAIR.bank.isolated()
            cfg = verify(a.root)
            if a.command == "record":
                with patch.object(source.PAIR.bank, "__spec__", __spec__):
                    source.PAIR.bank.record(a.root, cfg, 2)
            elif a.command == "worker":
                worker(cfg, a.job, a.output)
            else:
                audit(a.root, cfg)
