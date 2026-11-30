"""Verify and measure an explicitly partial acquisition without completing its roster."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import orchard_observation_development_bank as development
from . import orchard_observation_value as value
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "observed-information-opportunity-prefix-v144"


def audit(root, raw, model, output):
    plan = development.verify(root)
    evidence, training = read(raw), read(model / "verified_training.json")
    pair = development.PAIR
    registry = fingerprints([root / "protocol.json"])
    if (evidence["schema"] != pair.bank.SCHEMA or training["schema"] != value.SCHEMA or
            any(evidence["inputs"].get(k) != h for k, h in registry.items())):
        raise ValueError("Use the original attempts and the previously frozen geometry")
    pred = [model / "model.json", *(model / f"head_{s}.npz" for s in value.SEEDS)]
    hashes = fingerprints(pred)
    if any(training["inputs"].get(k) != h for k, h in hashes.items()):
        raise ValueError("The diagnostic geometry cannot be refitted on the new evidence")
    signed = evidence["inputs"] | hashes | fingerprints([raw, root / "seal.json", model / "verified_training.json", Path(__file__)])
    require_hashes(signed)
    optic = Path(plan["optics"])
    optics = pair.training.load_fit(optic)
    allowed = development.bank.decoder.station_allowances(plan)
    features = {}
    for allowance, rows in development.bank.decoder.rows_by_allowance(evidence, allowed).items():
        with patch.object(pair.training, "CORRIDOR_MM", allowance):
            for r in pair.training.bank_rows(evidence | dict(rows=rows), optics, signed):
                features[r["key"]] = r

    records, pose_requests = [], {}
    jobs = {j["id"]: j for j in plan["jobs"]}
    for row in evidence["rows"]:
        if row["status"] != "usable":
            records.append(row)
            continue
        chosen = features[f"{row['station']}:{row['index']:02d}"]
        receipt_path = Path(row["receipt"])
        receipt = read(receipt_path)
        setup_path = receipt_path.parents[1] / "setup.json"
        setup = read(setup_path)
        job = jobs[row["station"]]
        declared = job["probes"][row["index"]]
        if setup["job"] != job or any(receipt[k] != v for k, v in declared.items()):
            raise ValueError("The actual exposure and terminal command must match the extended registration")
        # V141 consumes only the predeclared terminal request. The randomized short distance
        # is independently verified below; no executed plan or pixels are replaced.
        pose_requests[setup_path] = setup | dict(job=job | dict(probes=[
            {k: q[k] for k in ("index", "lateral_mm")} for q in job["probes"]]))
        short = receipt["frames"]["early"]["short_middle"]["observation"]
        require_hashes({short["path"]: short["sha256"]})
        signed[short["path"]] = short["sha256"]
        with patch.object(pair, "SHORT_M", receipt["short_m"]):
            observed, dist, later = pair.check_short(short, receipt, row["camera"])
        records.append(row | dict(short_view=observed, planned=chosen["planned"], planned_stamp_ns=chosen["planned_stamp_ns"],
               physical_mm=chosen["physical_mm"], contact=chosen["contact"], short_m=dist, long_m=later))
    def pose_contract(path):
        return pose_requests[path] if path in pose_requests else read(path)

    with patch.object(value, "read", pose_contract):
        pairs = list(value.read_pairs([dict(rows=records)], optics, signed))
    cal = value.load_bundle(model)["calibration"]
    score, agreement = [], Counter()
    for r, raw in zip(pairs, records, strict=True):
        if r["status"] != "usable":
            score.append(dict(key=r["key"], tree=r["tree"], status=r["status"]))
            continue
        a, b = (value.probability(r["profiles"][k], cal) for k in value.F.VIEW_NAMES)
        y = r["contact"]
        gain = value.loss(a, y)-value.loss(b if b is not None else a, y)
        agreement[gain] += 1
        score.append(dict(key=r["key"], tree=r["tree"], status=r["status"], contact=y, short=a, long=b, gain=gain,
                          short_m=raw["short_m"], long_m=raw["long_m"], extra_sim_s=r["extra_sim_s"]))
    counts = Counter(r["status"] for r in score)
    if len(score) != sum(len(r["probes"]) for r in plan["jobs"]):
        raise ValueError("The report must retain not-yet-attempted outcomes")
    require_hashes(signed)
    save(output, dict(schema=SCHEMA, inputs=signed, rows=score, status=counts, gains={str(k): v for k, v in sorted(agreement.items())},
         scope="Explicit prefix data check with earlier frozen geometry. Counts of gains are documentary, not a new model fit, "
               "test cohort, policy effect or reason to modify the remaining registered acquisition."))
    print(json.dumps(dict(status=counts, gains=dict(agreement))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "physics", "checkpoint", "output"):
        p.add_argument("--" + k, required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    torch.set_num_threads(2)
    with sealed_hash_session():
        audit(a.root, a.physics, a.checkpoint, a.output)
