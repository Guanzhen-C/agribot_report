"""Resume the same registered contrasts with process-local evidence hashing."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import orchard_native_radius_contrast as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


def run(command, root):
    with sealed_hash_session():
        folder = root.parent if command == "worker" else root
        roster = folder / "roster.json"
        lock = read(roster)
        if lock["stage"] != native.SCHEMA or len(lock["cases"]) != len(native.ORDER):
            raise ValueError("Keep the original scope and sealed case schedules")
        if command == "record":
            with patch.object(native.trial.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
                native.trial.NATIVE.reference.tolerance.cross.record(root, len(native.ORDER))
            return
        with (patch.object(native.trial, "verify_case", native.checked), patch.object(native.trial, "SCHEMA", native.SCHEMA),
              patch.object(native.trial.scoring, "ranker", native.assigned_rank(native.trial.scoring.ranker))):
            if command == "worker":
                native.trial.worker(root)
            else:
                native.audit(root)
                proof = root / "verified_contact_contrast.json"
                inputs = fingerprints([roster, proof, Path(__file__), Path(__file__).with_name("sealed_hash_session.py")])
                require_hashes(inputs)
                save(root / "verification_runner.json", dict(inputs=inputs,
                     scope="SHA-256 is recomputed for each file on first use in every child and audit process. "
                           "Repeated lookups require unchanged device, inode, size and nanosecond timestamps."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("record", "worker", "audit"))
    p.add_argument("--root", required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    run(a.command, a.root)
