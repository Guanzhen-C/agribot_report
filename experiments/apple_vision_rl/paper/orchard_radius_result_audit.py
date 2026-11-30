"""Bind physical radius groups and fit-cache lookups to the sealed SDF declaration."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import orchard_radius_holdout as holdout
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def canonicalize(report, protocol):
    registered = {j["id"]: j["radius_mm"] for j in protocol["jobs"]}
    rows = []
    for r in report["rows"]:
        nominal = registered[r["park"]]
        if not abs(r["cylinder_radius_mm"] - nominal) <= 1e-9:
            raise ValueError("A certificate may not conceal a physical radius change")
        rows.append(r | dict(cylinder_radius_mm=nominal))
    counts = {"by_radius": {str(radius): dict(Counter(r["bilateral"] for r in rows if r["cylinder_radius_mm"] == radius))
                             for radius in sorted(set(registered.values()))},
              "unscorable_by_radius": dict(Counter(str(r["cylinder_radius_mm"]) for r in rows if not r["paired_features"]))}
    return report | dict(rows=rows, counts=report["counts"] | counts)


def run(old, declared, paired, bank, optics, out):
    source, lock = (bank / k for k in ("verified_radius_pairs.json", "protocol.json"))
    raw, registered = map(read, (source, lock))
    corrected = canonicalize(raw, registered)
    signed = raw["inputs"] | fingerprints([source, lock, Path(__file__)])
    require_hashes(signed)
    corrected["inputs"] = signed

    def sealed_inputs(path):
        return corrected if path == source else read(path)

    # Retain the prior signed run. Only radius keys in this separate rerun match the exact registered decimal values.
    with patch.object(holdout, "read", sealed_inputs):
        holdout.run(old, declared, paired, bank, optics, out)
    save(out / "verified_radius_mechanism.json", corrected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "declared", "paired", "radius-bank", "optics", "output"):
        p.add_argument("--" + name, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    run(a.old, a.declared, a.paired, a.radius_bank, a.optics, a.output)
