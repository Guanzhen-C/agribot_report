"""Reissue only V106 assignments that could not start for missing lock metadata."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_native_contact_boundary as boundary
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


REISSUE = "native-contact-deadline-metadata-v107"
ORDER = tuple(x for x in boundary.pair.ASSIGNMENTS if x[0] == boundary.pair.PARKS[0])
DEADLINE_NS = [boundary.LIVE.T_SIM_NS, boundary.LIVE.T_WALL_NS]


def freeze(prior, out):
    roster, proof = prior / "roster.json", prior / "verified_boundary.json"
    p, measured = read(roster), read(proof)
    if p.get("intervention") != boundary.SCHEMA or measured["pending"] or DEADLINE_NS != [8_000_000_000, 12_000_000_000]:
        raise ValueError("Keep the original completed batch and its horizon")
    signed = p["inputs"] | measured["inputs"] | fingerprints([roster, proof, Path(__file__), Path(boundary.__file__)])
    cases = []
    for park, action in ORDER:
        assigned, = [r for r in p["cases"] if (r["park_id"], r["assigned_action"]) == (park, action)]
        case = prior / assigned["id"]
        file, result, log = case / "protocol.json", case / "exit.json", case / "run.log"
        protocol, exit_code = read(file), read(result)
        if ("deadline_ns" in protocol or exit_code["code"] != 1 or exit_code["job"] != assigned or
                not log.read_text().endswith("KeyError: 'deadline_ns'\n") or (case / "trial/mission.json").exists()):
            raise ValueError("Only pre-start metadata failures may be reissued")
        signed |= protocol["inputs"] | exit_code["inputs"] | fingerprints([file, result, log])
        cases.append((protocol, assigned | dict(id=f"{park}_reissue_{action}", reissues=str(case))))
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    files = []
    for protocol, row in cases:
        file = out / row["id"] / "protocol.json"
        file.parent.mkdir()
        save(file, protocol | dict(case=row, inputs=signed, deadline_ns=DEADLINE_NS))
        files.append(file)
    save(out / "roster.json", p | dict(cases=[row for _, row in cases], parks={k: p["parks"][k] for k, _ in ORDER},
         inputs=signed | fingerprints(files), reissue=REISSUE, prior=str(roster)))


def contract(root):
    p = read(root / "roster.json")
    if p.get("reissue") != REISSUE or [(r["park_id"], r["assigned_action"]) for r in p["cases"]] != list(ORDER):
        raise ValueError("Only re-run the assignments that did not physically start")
    require_hashes(p["inputs"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "prior"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        if a.prior is None:
            p.error("Keep the prior signed pre-start failures")
        freeze(a.prior, a.root)
    elif a.command == "record":
        contract(a.root)
        with patch.object(boundary.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            boundary.NATIVE.reference.tolerance.cross.record(a.root, len(ORDER))
    elif a.command == "worker":
        contract(a.root.parent)
        with patch.object(boundary.pair, "ASSIGNMENTS", ORDER):
            boundary.worker(a.root)
    else:
        contract(a.root)
        with patch.object(boundary.pair, "ASSIGNMENTS", ORDER):
            boundary.audit(a.root)
        summary = read(a.root / "verified_boundary.json")
        print(json.dumps(dict(reissue=REISSUE, pending=len(summary["pending"]))), flush=True)
