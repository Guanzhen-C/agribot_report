"""Run the registered short retreat through the class used by the real simulator worker."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from . import orchard_short_retreat_capture as paired
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "same-short-retreat-runtime-import-reissue"


def freeze(original, out):
    p = paired.verify(original)
    attempts = sorted((original / "attempts").glob("*.json"))
    completed = [read(f) for f in attempts]
    if not completed or len(completed) == len(p["jobs"]) or any(not r["data"] for r in completed):
        raise ValueError("Require the interrupted pre-audit batch with its observed original downward routes")
    branches = {r["job"]["id"]: paired.route(original / r["job"]["id"], paired.DOWNWARD) for r in completed}
    sig = p["inputs"] | fingerprints([original / "protocol.json", original / "seal.json", Path(__file__), *attempts])
    for r in completed:
        sig |= r["inputs"]
    require_hashes(sig)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", p | dict(inputs=sig, reissue=SCHEMA, incorrect_batch=str(original),
         observed_unaltered_attempts=branches,
         scope=p["scope"]+" Patch the class actually imported by WholePick; keep failed setup receipts separately."))
    save(out / "seal.json", dict(inputs=fingerprints([out / "protocol.json"])))
    print(json.dumps(dict(preserved_wrong_branch=len(completed), registered=len(p["jobs"]))), flush=True)


def worker(root, cfg, job):
    from paper import chain_oracle, chain_runtime

    actual = chain_runtime.ChainChecks
    if actual is not chain_oracle.ChainChecks or paired.SHORT not in chain_oracle.RETREATS:
        raise ValueError("The native runtime must import the installed original authorized menu")
    previous = actual.check_current_grasp

    def checked(self, measured):
        with patch.object(chain_oracle, "RETREATS", (paired.SHORT,)):
            result = previous(self, measured)
        if result["labels"] == [1, 1, 1, 1] and result["details"]["selected_retreat_m"] != list(paired.SHORT):
            raise ValueError("No closure on a different validated branch may be counted")
        save(root / job["id"] / "short_branch_check.json", dict(module=actual.__module__,
             selected=result["details"].get("selected_retreat_m"), complete=result["labels"] == [1, 1, 1, 1],
             allowed=list(paired.SHORT)))
        return result

    with patch.object(actual, "check_current_grasp", checked):
        paired.capture.worker(root, cfg, job)


def audit(root, cfg):
    paired.audit(root, cfg)
    out = root / "verified_retreat_pairs.json"
    result = read(out)
    signed = fingerprints([out, Path(__file__)])
    for r in result["rows"]:
        if r["trace"]:
            path = root / r["job"]["id"] / "short_branch_check.json"
            witness = read(path)
            if (witness["module"] != "paper.chain_oracle" or not witness["complete"] or
                    witness["selected"] != list(paired.SHORT) or r["trace"]["short"]["branch"] != witness["selected"]):
                raise ValueError("Actual loaded branch does not reflect the original runtime class")
            signed |= fingerprints([path])
    require_hashes(signed)
    save(root / "verified_runtime_reissue.json", dict(inputs=signed, reissue=SCHEMA,
         attempts=str(out), preserved=cfg["incorrect_batch"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "worker", "record", "audit"))
    for k in ("root", "original"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=k == "root")
    p.add_argument("--job")
    p.add_argument("--limit", type=int, default=sum(map(len, paired.capture.PARKS.values())))
    args = p.parse_args()
    with sealed_hash_session():
        if args.mode == "freeze":
            freeze(args.original, args.root)
        else:
            if os.environ.get("ROS_DOMAIN_ID") != "96" or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
                raise RuntimeError("Use the original private loopback simulator")
            cfg = paired.verify(args.root)
            if cfg.get("reissue") != SCHEMA:
                raise ValueError("No uncontrolled replacement of the original attempt")
            if args.mode == "worker":
                job, = [j for j in cfg["jobs"] if j["id"] == args.job]
                worker(args.root, cfg, job)
            elif args.mode == "record":
                with patch.object(paired.capture, "__spec__", __spec__):
                    paired.capture.record(args.root, cfg, args.limit)
            else:
                audit(args.root, cfg)
