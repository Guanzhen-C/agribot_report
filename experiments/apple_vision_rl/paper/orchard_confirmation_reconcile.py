"""Keep an observed failed mission if its recording coordinator exited before making a receipt."""

import argparse
from pathlib import Path
import subprocess
import sys

from . import orchard_contact_confirmation as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def reconcile(root, ident, coordinator_exit):
    if coordinator_exit != 143:
        raise ValueError("Only a confirmed terminated coordinator is supported")
    cmdlines = subprocess.run(["ps", "-eo", "args="], check=True, text=True, capture_output=True).stdout.splitlines()
    if any(f"-m {study.__name__} " in line and str(root) in line for line in cmdlines):
        raise ValueError("Do not recover a receipt while any original coordinator or worker is active")
    lock = root / "roster.json"
    roster = read(lock)
    if roster["schema"] != study.SCHEMA:
        raise ValueError("Use the original sealed orchard roster")
    assigned, = [r for r in roster["cases"] if r["id"] == ident]
    case = root / ident
    receipt = case / "exit.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    started = [r["id"] for r in roster["cases"] if not (root / r["id"] / "exit.json").exists()
               and (root / r["id"] / "run.log").is_file()]
    if started != [ident]:
        raise ValueError("Exactly one launched but unreceipted assignment is required")
    require_hashes(roster["inputs"])
    out = case / "trial"
    p, mission = read(case / "protocol.json"), read(out / "mission.json")
    log = case / "run.log"
    reason = mission.get("error")
    if (p["case"] != assigned or not reason or mission["status"] != "failed" or not mission["executed"] or
            mission["physical_can"] or mission["manifest"]["paper_target_site"] != assigned["site"] or
            not log.read_text().splitlines()[-1].endswith(f": {reason}")):
        raise ValueError("Only a verified terminal native failure can be recovered here")
    files = sorted(f for f in out.rglob("*") if f.is_file() and f.suffix in (".json", ".jsonl", ".npz", ".mp4", ".sdf"))
    save(receipt, dict(job=assigned, code=coordinator_exit,
         argv=[sys.executable, "-m", study.__name__, "worker", "--root", str(case)],
         inputs=fingerprints([*files, log, lock, Path(__file__)]),
         recovery=dict(source="terminated coordinator; native mission already reported failure",
                       coordinator_exit=coordinator_exit, worker_exit=None, worker_argv_reconstructed=True,
                       native_error=reason, replayed=False)))
    print(f"Recovered {ident}: {reason}. Worker exit was not observed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--id", required=True)
    parser.add_argument("--coordinator-exit", required=True, type=int)
    args = parser.parse_args()
    reconcile(args.root, args.id, args.coordinator_exit)
