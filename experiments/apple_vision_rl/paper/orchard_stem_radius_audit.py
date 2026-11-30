"""Decode the physical radius cross without changing the nominal probe decoder."""

import argparse
import math
from pathlib import Path
from unittest.mock import patch

from . import orchard_stem_radius_cross as cross
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read


def station_allowances(plan):
    return {j["id"]: j["radius_mm"] - 1000. * cross.CLOSE_M for j in plan["jobs"]}


def rows_by_allowance(source, allowances):
    groups = {v: [] for v in allowances.values()}
    for row in source["rows"]:
        value = allowances[row["station"]]
        if row["status"] == "usable" and not math.isclose(row["physical_capture_limit_mm"], value, abs_tol=1e-8):
            raise ValueError("The original measured shape and the registered station allowance differ")
        groups[value].append(row)
    return groups


def audit(root, optics):
    lock = root / "protocol.json"
    plan = read(lock)
    ref = read(Path(plan["nominal_source"]) / "protocol.json")
    if plan["study"] != cross.SCHEMA or plan["jobs"] != cross.jobs_from(ref):
        raise ValueError("Use the registered cross rather than a nominal contact station")
    signed = plan["inputs"] | fingerprints([lock, Path(__file__)])
    require_hashes(signed)
    for job in plan["jobs"]:
        if not (root / "attempts" / (job["id"] + ".json")).is_file():
            raise RuntimeError("Wait for all original arms to complete before auditing")
    training = cross.base.pair.training
    truth = cross.base.pair.truth
    nominal = training.bank_rows
    measure = truth.audit
    allowed = station_allowances(plan)

    def decode(source, calibration, hashes):
        output = []
        hashes.update(signed)
        for allowance, group in rows_by_allowance(source, allowed).items():
            # The nominal function uses this constant only to validate and record the label allowance.
            # Its pre-action image descriptor has no argument for the planted radius.
            with patch.object(training, "CORRIDOR_MM", allowance):
                output.extend(nominal(source | dict(rows=group), calibration, hashes))
        return output

    def physical(folder, output):
        if not output.is_file():
            measure(folder, output)
            return
        verified = read(output)
        require_hashes(verified["inputs"])
        if (folder != root or verified["schema"] != truth.SCHEMA or
                verified["inputs"].get(str(lock)) != signed[str(lock)] or
                len(verified["rows"]) != sum(len(j["probes"]) for j in plan["jobs"])):
            raise ValueError("The cached raw-physics audit is not from this sealed run")

    with (patch.object(training, "bank_rows", decode), patch.object(truth, "audit", physical)):
        cross.audit(root, plan, optics)
    evidence = root / "verified_radius_pairs.json"
    verified = read(evidence)
    if verified["inputs"].get(str(Path(__file__))) != signed[str(Path(__file__))]:
        raise ValueError("The evidence no longer identifies the actual decoder")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=lambda v: Path(v).resolve())
    p.add_argument("--optics", required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    cross.base.pair.bank.isolated()
    audit(a.root, a.optics)
