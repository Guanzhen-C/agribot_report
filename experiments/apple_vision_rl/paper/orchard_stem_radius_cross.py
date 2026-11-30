"""Cross a declared stem-radius perturbation with three measured parked offsets."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_dense_contact_edges as base
from .approach_capture import fingerprints, require_hashes
from .contact_protocol import CLOSE_M
from .joint_stations import read, save


SCHEMA = "paired-stem-radius-mechanism-v122"
RADII_MM = (1.55, 2.05)
NOMINAL_MM = 1.8
OFFSETS_MM = (-.48, 0., .48)


def jobs_from(reference):
    jobs = []
    for original in reference["jobs"]:
        rng = random.Random(f"{SCHEMA}:{original['tree']}")
        radii, offsets = list(RADII_MM), list(OFFSETS_MM)
        rng.shuffle(radii)
        rng.shuffle(offsets)
        probes = [dict(index=i, lateral_mm=x) for i, x in enumerate(offsets)]
        for radius in radii:
            jobs.append(original | dict(id=f"{original['id']}_r{round(radius * 100):03d}",
                        nominal_station=original["id"], radius_mm=radius, probes=probes,
                        science_scope="controlled_stationary_stem_radius_not_a_native_harvest"))
    return jobs


def freeze(source, out):
    protocol, witnesses = (source / n for n in ("protocol.json", "verified_edge_witnesses.json"))
    reference, observed = map(read, (protocol, witnesses))
    if reference["study"] != base.SCHEMA or observed["schema"] != base.SCHEMA:
        raise ValueError("Use the original physically witnessed nominal stations")
    expected = {(j["id"], x) for j in reference["jobs"] for x in OFFSETS_MM}
    found = {(r["park"], r["commanded_mm"]) for r in observed["rows"] if r["paired_features"]}
    if not expected <= found:
        raise ValueError("All nominal control probes must be measured before the synthetic perturbation")
    signed = reference["inputs"] | observed["inputs"] | fingerprints([protocol, witnesses, Path(__file__),
                             Path(base.__file__), Path(base.pair.__file__), Path(base.pair.bank.__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "protocol.json", reference | dict(study=SCHEMA, nominal_source=str(source), inputs=signed,
         jobs=jobs_from(reference), scope="Only the target stem's simulated visual and collision radii change; "
         "the private planning scene uses the matched collision radius. Offsets and tree stations are registered "
         "before collection. Nominal controls are archived V120 probes, not new randomized 1.8 mm repeats."))


def mutate_world(path, model, radius_mm):
    if radius_mm not in RADII_MM:
        raise ValueError("Use only the predeclared radius levels")
    variant = ET.parse(path)
    target = variant.find(f"world/model[@name='{model}']/link[@name='fruit']")
    if target is None:
        raise ValueError("The generated target must have one fruit link")
    for location in ("visual[@name='scanned_stem']", "collision[@name='grasp_stem']"):
        element = target.find(location + "/geometry/cylinder/radius")
        if element is None or float(element.text) != NOMINAL_MM / 1000:
            raise ValueError("Only the original matching stem cylinder may be changed")
        element.text = f"{radius_mm / 1000:.7f}"
    variant.write(path, encoding="utf-8", xml_declaration=True)


def worker(config, id_, out):
    import full_local
    from . import chain_runtime

    j, = [r for r in config["jobs"] if r["id"] == id_]
    prepare, fruit_object = full_local.prepare, chain_runtime.fruit_object
    target = None

    def private_world(source, folder, *args, **kw):
        nonlocal target
        manifest = prepare(source, folder, *args, **kw)
        target, = manifest["pickup_stops"][0]["target_models"]
        world = folder / "world.sdf"
        if world.is_symlink() or world.resolve().parent != folder.resolve():
            raise ValueError("Radius variants must use a freshly generated private world file")
        mutate_world(world, target, j["radius_mm"])
        return manifest

    def private_planning_shape(name, *args, **kw):
        obj = fruit_object(name, *args, **kw)
        if name == target:
            obj.primitives[1].dimensions[1] = j["radius_mm"] / 1000
        return obj

    with (patch.object(full_local, "prepare", private_world),
          patch.object(chain_runtime, "fruit_object", private_planning_shape)):
        base.pair.worker(config, id_, out)


def audit(root, config, optics):
    with patch.object(base, "SCHEMA", SCHEMA):
        base.audit(root, optics)
    perturbed, nominal = (p / "verified_edge_witnesses.json" for p in (root, Path(config["nominal_source"])))
    observed, reference = map(read, (perturbed, nominal))
    compare = {(r["park"], r["commanded_mm"]): r for r in reference["rows"]}
    registry = {j["id"]: j for j in config["jobs"]}
    rows = []
    for r in observed["rows"]:
        j = registry[r["park"]]
        if abs(j["radius_mm"] - r["cylinder_radius_mm"]) > 1e-9 or j["tree"] != r["tree"]:
            raise ValueError("Observed physical shape differs from the declared radius")
        old = compare[(j["nominal_station"], r["commanded_mm"])]
        predicted = abs(r["actual_mm"]) < j["radius_mm"] - 1000 * CLOSE_M
        rows.append(r | dict(nominal=old, nominal_agrees=r["bilateral"] == old["bilateral"],
                             fitted_shape_oracle_agrees=predicted == r["bilateral"]))
    signed = config["inputs"] | observed["inputs"] | reference["inputs"] | fingerprints([nominal, perturbed])
    require_hashes(signed)
    counts = dict(scheduled=sum(len(j["probes"]) for j in config["jobs"]), measured=len(rows),
                  paired=sum(r["paired_features"] for r in rows), changes=sum(not r["nominal_agrees"] for r in rows),
                  by_radius={str(radius): dict(Counter(r["bilateral"] for r in rows if r["cylinder_radius_mm"] == radius))
                             for radius in RADII_MM})
    save(root / "verified_radius_pairs.json", dict(schema=SCHEMA, rows=rows, counts=counts, inputs=signed,
         scope="Contact mechanism sensitivity in the private simulator. The known shape plus true offset is an "
         "audit oracle, not a model given these values at inference."))
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "source", "output", "optics"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.source, a.root)
    else:
        base.pair.bank.isolated()
        config = read(a.root / "protocol.json")
        reference = read(Path(config["nominal_source"]) / "protocol.json")
        if config["study"] != SCHEMA or config["jobs"] != jobs_from(reference):
            raise ValueError("Use the exact registered radius and offset cross")
        require_hashes(config["inputs"])
        if a.command == "record":
            with patch.object(base.pair.bank, "__spec__", __spec__):
                base.pair.bank.record(a.root, config, len(config["jobs"]))
        elif a.command == "worker":
            worker(config, a.job, a.output)
        else:
            audit(a.root, config, a.optics)
