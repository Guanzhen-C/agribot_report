"""Acquire physically witnessed closures on both sides of the stem's capture boundary."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_contact_truth as mechanics
from . import orchard_paired_baseline_contact_bank as pair
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "paired-dense-contact-boundary-v120"
OFFSETS_MM = (-.56, -.52, -.48, -.44, 0., .44, .48, .52, .56)
SOURCES = (
    ("20261122_new_contact_test_park_v113", "t53004_007", "central_leader", "measured_drive"),
    ("20261122_disjoint_visible_park_screen_v114/central_leader", "t53000_005", "central_leader", "nominal_arm_checked"),
    ("20261122_disjoint_visible_park_screen_v114/open_v", "t63010_005", "open_v", "nominal_arm_checked"),
)
BANNED = (
    "20261121_calibrated_contact_bank_v66/protocol.json",
    "20261122_paired_baseline_contact_bank_v111/protocol.json",
    "20261122_preterminal_confirmation_v92/roster.json",
    "20261122_native_rank_disagreement_v108/roster.json",
    "20261122_disjoint_forward_observation_v119/roster.json",
)


def schedule(tree):
    values = list(OFFSETS_MM)
    random.Random(f"{SCHEMA}:{tree}").shuffle(values)
    return [dict(index=i, lateral_mm=x) for i, x in enumerate(values)]


def freeze(root, out):
    source_files = [root / s for s in BANNED]
    declarations = [read(p) for p in source_files]
    used = {r["tree"] for d in declarations for r in [*d.get("jobs", ()), *d.get("parks", {}).values(), *d.get("cases", ())]}
    chain = declarations[0]["chain"]
    signed = fingerprints([*source_files, Path(__file__), Path(pair.__file__), Path(mechanics.__file__), Path(chain)])
    for d in declarations:
        signed.update(d["inputs"])
    require_hashes(signed)
    jobs = []
    for source, tag, layout, kind in SOURCES:
        plan, facts = [root / source / n for n in ("nominations.json", "verified.json")]
        lock, observed = map(read, (plan, facts))
        proof = observed["parks"][tag]
        row, = [r for r in lock["rows"] if tag in r["parks"]]
        if (row["tree"] in used or not proof["robust_arm_pair"] or row["site"] != proof["site"] or
                row["tree"] != proof["tree"]):
            raise ValueError("Only a distinct arm-verified park may supply a boundary probe")
        pose = row["parks"][tag]["base"]
        signed |= lock["inputs"] | observed["inputs"] | fingerprints([plan, facts, Path(lock["catalogue"])])
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        jobs.append(dict(id=tag, tree=row["tree"], site=row["site"], layout=layout, split="train",
                         park=[*pose[:2], float(yaw)], reference_pose=pose, reference_kind=kind,
                         catalogue=lock["catalogue"], probes=schedule(row["tree"]),
                         science_scope="stationary_probe_not_native_policy"))
        used.add(row["tree"])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "protocol.json", dict(schema=pair.bank.SCHEMA, study=SCHEMA, inputs=signed, jobs=jobs,
         chain=chain, groups=dict(train=[r["tree"] for r in jobs]), short_m=pair.SHORT_M, long_m=pair.bank.MID_M,
         scope="A fixed symmetric schedule of genuine, collision-checked labels in the unchanged private orchard. "
               "Stationary probes only, no implied ability to identify the fruit after driving or to keep it in a tray."))


def witness_geometry(row):
    probe = Path(row["receipt"])
    record = read(probe)
    state = read(Path(record["links"]))
    stamp, = state["ramps"]
    world = probe.parent.parent / "scene/world.sdf"
    shape = mechanics.geometry(world, record["model"])
    result = mechanics.closure_summary(state["packets"], stamp, shape)
    segment = np.asarray(result["pre_ramp"]["finite_axis_m"])
    vector = segment[1] - segment[0]
    slopes = vector[1:] / vector[0]
    if not np.isfinite(slopes).all():
        raise ValueError("Nonfinite post-hoc slope witness")
    return dict(commanded_mm=record["lateral_mm"], actual_mm=row["physical_mm"],
                true_axis_slope=slopes.tolist(), cylinder_radius_mm=1000. * shape["radius_m"],
                bilateral=row["contact"], scope="Mechanical audit only; no pose or contact from this receipt is an inference input")


def audit(root, optics):
    with patch.object(pair, "STUDY", SCHEMA):
        pair.audit(root, optics)
    index = root / "verified_baselines.json"
    data = read(index)
    rows = []
    for r in data["rows"]:
        if r["status"] == "usable":
            rows.append(dict(tree=r["tree"], park=r["station"], probe=r["index"], key=r["key"],
                             paired_features=all(r["features_by_baseline"].values()), **witness_geometry(r)))
    save(root / "verified_edge_witnesses.json", dict(schema=SCHEMA, rows=rows, counts=data["counts"],
         paired_closures=data["paired_closures"], inputs=data["inputs"] | fingerprints([index, Path(__file__), Path(mechanics.__file__)]),
         scope="One physical label per actual close, with both pre-action baseline features stored separately. "
               "The true post-hoc axis is for mechanism checks only, never for a policy prediction."))
    print(json.dumps(dict(closed=len(rows), supported=data["paired_closures"], by_tree={str(t): Counter(
          r["bilateral"] for r in rows if r["tree"] == t) for t in sorted({r["tree"] for r in rows})})), flush=True)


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
        pair.bank.isolated()
        config = read(a.root / "protocol.json")
        if config.get("study") != SCHEMA or any(j["probes"] != schedule(j["tree"]) for j in config["jobs"]):
            raise ValueError("The registered closure schedule and physical decoder cannot change")
        require_hashes(config["inputs"])
        if a.command == "record":
            with patch.object(pair.bank, "__spec__", __spec__):
                pair.bank.record(a.root, config, len(config["jobs"]))
        elif a.command == "worker":
            pair.worker(config, a.job, a.output)
        else:
            audit(a.root, a.optics)
