"""Finish the observation audit with the original frozen radius scorer in scope."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import orchard_native_observation_value as experiment
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


def finish(root):
    lock, intermediate = (root / n for n in ("roster.json", "verified_native.json"))
    plan, native = map(read, (lock, intermediate))
    if (plan["stage"] != experiment.SCHEMA or native["schema"] != experiment.native.NATIVE.reference.SCHEMA or
            native["pending"] or [r["id"] for r in native["rows"]] != [r["id"] for r in plan["cases"]]):
        raise ValueError("Wait for all original outcomes; no new simulation is permitted in this audit adapter")
    signed = native["inputs"] | fingerprints([intermediate, lock, Path(__file__)])
    require_hashes(signed)
    original = experiment.verify_case(root / plan["cases"][0]["id"], plan)
    settings_path = Path(original["radius_fit"])
    settings = read(settings_path)
    calibration = experiment.native.scoring.models
    rank = experiment.native.scoring.ranker(calibration.load_interval(Path(settings["fitted"])), settings["calibration"])

    def existing(output, filename):
        if output != root or filename != intermediate:
            raise ValueError("The adapter may only consume the original four-outcome digest")
        require_hashes(signed)

    with (patch.object(experiment.LIVE, "rank", rank),
          patch.object(experiment.native.NATIVE.reference, "audit", existing)):
        experiment.audit(root)

    report = root / "verified_observation_integrations.json"
    save(root / "verified_observation_audit_adapter.json", dict(
         inputs=signed | fingerprints([report, settings_path]), evidence=str(report),
         scope="Reproduce the observation choices from the same paired RGB-D and V125 radius scorer. "
               "V142 already completed the original native closure/custody check; no action is re-issued."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=lambda x: Path(x).resolve(), required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    with sealed_hash_session():
        finish(a.root)
