"""Register new before-close information opportunities at genuinely different parked poses."""

import argparse
import json
from pathlib import Path
import random
from unittest.mock import patch

from scipy.spatial.transform import Rotation

from . import orchard_radius_confirmation_bank as bank
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "physically-paired-observation-opportunity-development-v143"
STATIONS = ("t53001_000", "t53001_001", "t53007_001", "t63002_001")
RADII_MM = (1.55, 2.05)
SHORT_M = (.0135, .0178)
EDGE_DELTA_MM = .045
PAIR, CROSS = bank.PAIR, bank.cross


def probes(park, radius):
    allowance = radius-1000.*CROSS.CLOSE_M
    edge = [round(sign*(allowance+d), 6) for sign in (-1, 1) for d in (-EDGE_DELTA_MM, EDGE_DELTA_MM)]
    menu = [(shift, distance) for shift in edge for distance in SHORT_M]
    random.Random(f"{SCHEMA}:{park}:{radius:.2f}").shuffle(menu)
    return [dict(index=i, lateral_mm=o, short_m=m) for i, (o, m) in enumerate(menu)]


def freeze(survey, chain_file, optics, out):
    evidence = survey / "verified_screen.json"
    measured, reference = read(evidence), read(chain_file)
    if measured["schema"] != bank.sites.SCHEMA or reference["study"] != CROSS.base.SCHEMA:
        raise ValueError("Use the earlier disjoint arm screen and the original checked approach")
    candidates = {r["park_id"]: r for r in measured["rows"]}
    archived = measured["inputs"] | reference["inputs"]
    direct = fingerprints([evidence, chain_file, Path(reference["chain"]), optics, Path(__file__), Path(bank.__file__),
                           Path(PAIR.__file__), Path(PAIR.bank.__file__), Path(CROSS.__file__)])
    jobs, positions = [], {}
    for park in STATIONS:
        candidate = candidates[park]
        group = survey / candidate["layout"]
        source, proof = group / "nominations.json", group / "verified.json"
        nominated, certified = read(source), read(proof)
        found, = [r for r in nominated["rows"] if park in r["parks"]]
        rec = certified["parks"][park]
        if (not rec["robust_arm_pair"] or rec["site"] != found["site"] or rec["tree"] != found["tree"] or
                int(park[1:6]) != rec["tree"]):
            raise ValueError("The station needs its own physical pose and arm feasibility")
        pose = found["parks"][park]["base"]
        positions[park] = pose
        yaw = float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])
        dependency = fingerprints([source, proof, Path(rec["arm_proof"]), Path(nominated["catalogue"])])
        archived |= nominated["inputs"] | certified["inputs"]
        direct |= dependency
        order = sorted(RADII_MM, reverse=park in ("t53001_001", "t63002_001"))
        for radius in order:
            jobs.append(dict(id=f"{park}_r{round(100*radius):03}", park_id=park, tree=rec["tree"], site=rec["site"],
                             layout=candidate["layout"], split="train", park=[*pose[:2], yaw], reference_pose=pose,
                             catalogue=nominated["catalogue"], radius_mm=radius, probes=probes(park, radius)))
    if positions["t53001_000"] == positions["t53001_001"]:
        raise ValueError("Same-fruit observations must use the two separately checked relative poses")
    require_hashes(archived | direct)
    out.mkdir(parents=True, exist_ok=False)
    protocol = out / "protocol.json"
    save(protocol, dict(schema=PAIR.bank.SCHEMA, study=SCHEMA, optics=str(optics), inputs=direct, audit_inputs=archived,
         jobs=jobs, chain=reference["chain"], groups=dict(train=sorted({j["tree"] for j in jobs})),
         long_m=PAIR.bank.MID_M, randomized_short_m=SHORT_M, radii_mm=RADII_MM, edge_delta_mm=EDGE_DELTA_MM,
         scope="Development only. Repeated t53001 fruit with two arm-checked poses, another central leader and an "
               "open-v park of an already exposed tree. No held-out or live harvesting claim. Only the target "
               "width and registered checked viewpoint differ from the nominal private fixture."))
    save(out / "seal.json", dict(schema=SCHEMA, inputs=fingerprints([protocol])))
    print(json.dumps(dict(trees=3, parks=len(positions), jobs=len(jobs), physical_probes=sum(len(j["probes"]) for j in jobs))),
          flush=True)


def verify(root):
    seal = read(root / "seal.json")
    require_hashes(seal["inputs"])
    x = read(root / "protocol.json")
    if (seal["schema"] != SCHEMA or x["study"] != SCHEMA or
            {j["park_id"] for j in x["jobs"]} != set(STATIONS) or len(x["jobs"]) != len(STATIONS)*len(RADII_MM) or
            any(j["radius_mm"] not in RADII_MM or j["probes"] != probes(j["park_id"], j["radius_mm"]) for j in x["jobs"])):
        raise ValueError("The pose, offsets, radii and short baselines were sealed before acquisition")
    require_hashes(x["inputs"])
    return x


def worker(plan, ident, output):
    job, = [r for r in plan["jobs"] if r["id"] == ident]
    by_folder = {f"probe_{r['index']:02d}": r["short_m"] for r in job["probes"]}
    original = PAIR.with_short

    def varied(capture):
        wrapped = original(capture)

        def acquire(pick, fixture, folder, name, dest, live, stamps):
            with patch.object(PAIR, "SHORT_M", by_folder[folder.name]):
                return wrapped(pick, fixture, folder, name, dest, live, stamps)
        return acquire

    with (patch.object(PAIR, "with_short", varied), patch.object(CROSS, "RADII_MM", RADII_MM)):
        CROSS.worker(plan, ident, output)


def audit(root, plan):
    original = PAIR.check_short

    def measured(receipt, model, camera):
        if model["short_m"] not in SHORT_M:
            raise ValueError("No substitution of a short exposure is permitted")
        with patch.object(PAIR, "SHORT_M", model["short_m"]):
            return original(receipt, model, camera)

    with (patch.object(bank, "SCHEMA", SCHEMA), patch.object(PAIR, "check_short", measured)):
        bank.audit(root, plan, Path(plan["optics"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "survey", "chain", "optics", "output"):
        p.add_argument("--" + k, required=k == "root", type=lambda v: Path(v).resolve())
    p.add_argument("--job")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    with sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.survey, a.chain, a.optics, a.root)
        else:
            PAIR.bank.isolated()
            plan = verify(a.root)
            if a.mode == "record":
                with patch.object(PAIR.bank, "__spec__", __spec__):
                    PAIR.bank.record(a.root, plan, a.limit if a.limit is not None else len(plan["jobs"]))
            elif a.mode == "worker":
                worker(plan, a.job, a.output)
            else:
                audit(a.root, plan)
