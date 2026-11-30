"""Collect real correction motion from native near-limit postures on a training tree."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import orchard_vla_recovery_capture as recovery
from .approach_capture import fingerprints, require_hashes
from .continuous_orchard_live import limits
from .joint_stations import read


TRAIN_SITE = "background_83"
WRIST_PITCH_INDEX = 4
CLEARANCE_RAD = (.04, .18)


def near_lower_limit(run, spec, used):
    protocol, outcome, urdf = run/"protocol.json", run/"result.json", run/"scene"/"vehicle.urdf"
    recorded, result = read(protocol), read(outcome)
    if (recorded["site"] != spec["site"] or recorded["site"] != TRAIN_SITE or result["issued_chunks"] < 8
            or result.get("tray") or not np.allclose(recorded["park"], spec["park"], rtol=0., atol=1.e-6)):
        raise ValueError("A real failed VLA run at the same original training tree is required")
    require_hashes(recorded["inputs"])
    lower, upper, _ = limits(urdf)
    pins = fingerprints([Path(__file__), protocol, outcome, urdf])
    eligible = []
    for receipt in sorted(run.glob("chunk_????.json")):
        data = read(receipt)
        raw = receipt.with_suffix(".npz")
        if (not data.get("issued") or not data.get("finished") or raw in used
                or raw.name != data.get("observation")):
            continue
        with np.load(raw, allow_pickle=False) as packet:
            jq, pose, stamp = packet["joints"], packet["measured"], int(packet["sampled_ns"])
            if (jq.shape != (8,) or pose.shape != (8,) or not np.isfinite(np.r_[jq, pose]).all()
                    or packet["observations"].shape != (2, 3, 256, 256) or stamp != data["stamp_ns"]):
                raise ValueError("A causal camera and joint packet is required")
        margin = jq[WRIST_PITCH_INDEX]-lower[WRIST_PITCH_INDEX]
        if (CLEARANCE_RAD[0] <= margin <= CLEARANCE_RAD[1] and
                np.all(lower[:6] <= jq[:6]) and np.all(jq[:6] <= upper[:6])):
            eligible.append(dict(raw=raw, trace=receipt, region="descent", joints=jq, tcp=pose, stamp=stamp,
                                 clearance_rad=float(margin)))
    chosen = []
    for row in sorted(eligible, key=lambda c: c["clearance_rad"]):
        if all(np.linalg.norm(row["joints"][:6]-c["joints"][:6]) >= .08 for c in chosen):
            chosen.append(row)
            pins.update(fingerprints([row["raw"], row["trace"]]))
    if len(chosen) < 2:
        raise ValueError("Need two distinct actual previous postures near the original lower joint limit")
    return chosen[:4], pins


def run(args):
    prior = read(args.exclude)
    require_hashes(prior["inputs"])
    used = {Path(row["source"]).resolve() for row in prior["cases"]}

    def select(_, spec):
        chosen, pins = near_lower_limit(args.source, spec, used)
        return chosen, pins | fingerprints([args.exclude])

    with patch.object(recovery, "packets", select):
        recovery.run(args.reference, args.bench, args.fixed, args.source, args.source, args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bench", "fixed", "source", "exclude", "output"):
        p.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    run(p.parse_args())
