"""Collect short- and long-baseline observations of the same physical close."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import orchard_contact_bank as bank, orchard_contact_bank_audit as truth
from . import orchard_preclose_contact_study as training
from . import orchard_measured_park_screen as measured
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


STUDY = "native-length-paired-contact-exposures-v111"
SHORT_M = .0178
OFFSETS_MM = (-.68, -.36, 0., .36, .68)
SOURCES = (
    ("20261122_mobile_low_support_v100/measured_stops", "t53011_005"),
    ("20261122_mobile_low_support_v100/measured_stops", "t63000_004"),
    ("20261122_measured_stop_arm_screen_v98", "t63006_000"),
)


def probes(tree):
    menu = list(OFFSETS_MM)
    random.Random(f"{STUDY}:{tree}").shuffle(menu)
    return [dict(index=i, lateral_mm=q) for i, q in enumerate(menu)]


def freeze(source, out):
    from . import contact_trial, stem_transport_trial

    reference = source / "20261121_calibrated_contact_bank_v66/protocol.json"
    reserve = source / "20261122_preterminal_confirmation_v92/roster.json"
    challenge = source / "20261122_native_rank_disagreement_v108/roster.json"
    corpus, native, prior = map(read, (reference, reserve, challenge))
    excluded = ({r["tree"] for r in native["parks"].values()} | {r["tree"] for r in prior["cases"]} |
                {j["tree"] for j in corpus["jobs"]})
    signed = corpus["inputs"] | native["inputs"] | prior["inputs"] | fingerprints([
        reference, reserve, challenge, Path(__file__), Path(bank.__file__), Path(contact_trial.__file__),
        Path(truth.__file__), Path(training.__file__), Path(stem_transport_trial.__file__), Path(corpus["chain"])])
    jobs = []
    for folder, tag in SOURCES:
        parent = source / folder
        path = parent / "protocol.json"
        envelope = read(path)
        park = envelope["parks"][tag]
        lock, guard = (parent / park["layout"] / name for name in ("nominations.json", "verified.json"))
        declared, evidence = read(lock), read(guard)
        pose = np.asarray(park["poses"][0])
        candidate, = [r for r in declared["rows"] if tag in r["parks"]]
        tested = evidence["parks"][tag]
        cat = Path(declared["catalogue"])
        if (envelope["schema"] != measured.SCHEMA or park["tree"] in excluded or not tested["nominal_arm_pair"] or
                tested["tree"] != park["tree"] or tested["site"] != park["site"] or
                candidate["parks"][tag]["base"] != pose.tolist() or not np.isfinite(pose).all()):
            raise ValueError("New data may use only a distinct, actually observed and arm-checked park")
        signed |= envelope["inputs"] | declared["inputs"] | evidence["inputs"] | fingerprints([path, lock, guard, cat])
        x, y = pose[:2]
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        jobs.append(dict(id=tag, tree=park["tree"], site=park["site"], layout=park["layout"], split="train",
                         park=list(map(float, (x, y, yaw))), measured_park=pose.tolist(), catalogue=str(cat),
                         probes=probes(park["tree"]), science_scope="static_contact_acquisition_not_native_policy"))
        excluded.add(park["tree"])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "protocol.json", dict(schema=bank.SCHEMA, study=STUDY, inputs=signed, jobs=jobs, chain=corpus["chain"],
         groups=dict(train=[j["tree"] for j in jobs]), short_m=SHORT_M, long_m=bank.MID_M,
         scope="Same physical close labels both baselines. New development training contexts only; an annotated "
               "target and measured real contact are allowed for acquisition, never to bypass a native guard. "
               "Parked Gazebo only, no arrival or loaded-custody claim."))


def with_short(original):
    from .contact_trial import move

    def capture(pick, fixture, folder, name, dest, live, stamps):
        long = original(pick, fixture, folder, name, dest, live, stamps)
        if name != "early":
            return long
        short = dest + SHORT_M * pick.direction
        move(pick.arm, short, pick.q)
        observed = original(pick, fixture, folder, "short_middle", short, live, long["observation"]["matched_ns"])
        return long | dict(short_middle=observed)
    return capture


def worker(config, job, out):
    from . import stem_transport_trial, stem_view_trial

    j, = [r for r in config["jobs"] if r["id"] == job]
    with (patch.object(stem_transport_trial, "capture", with_short(stem_transport_trial.capture)),
          patch.object(stem_view_trial, "light_private_world", lambda *_: None)):
        bank.worker(config | dict(catalogue=j["catalogue"]), job, out)


def check_short(receipt, model, camera):
    s = truth.causal(receipt, model["command_ns"])
    early, middle, terminal = camera
    if not early["stamp"] < s["stamp"] < middle["stamp"] < terminal["stamp"]:
        raise ValueError("Both observation lengths must precede the very same command")
    short_measured = float(np.linalg.norm(np.asarray(s["tcp"][:3]) - np.asarray(early["tcp"][:3])))
    long_measured = float(np.linalg.norm(np.asarray(middle["tcp"][:3]) - np.asarray(early["tcp"][:3])))
    if (abs(short_measured - SHORT_M) > .0015 or abs(long_measured - bank.MID_M) > .0015 or
            np.linalg.norm(np.asarray(s["base"][:3]) - np.asarray(early["base"][:3])) > .004):
        raise ValueError("New receipt does not describe the planned shorter baseline from the original parked pose")
    return s, short_measured, long_measured


def audit(root, optical):
    torch.set_num_threads(2)
    p = root / "verified_physics.json"
    truth.audit(root, p)
    native = read(p)
    signed = native["inputs"] | fingerprints([p, optical, Path(__file__)])
    require_hashes(signed)
    optics = training.load_fit(optical)
    long_rows = training.bank_rows(native, optics, signed)
    keys = {r["key"]: r for r in long_rows}
    report = []
    for r in native["rows"]:
        if r["status"] != "usable":
            report.append(r)
            continue
        key = f"{r['station']}:{r['index']:02d}"
        long = keys[key]
        probe = read(Path(r["receipt"]))
        image = probe["frames"]["early"]["short_middle"]["observation"]
        signatures = {image["path"]: image["sha256"]}
        require_hashes(signatures)
        signed |= signatures
        s, short_m, long_m = check_short(image, probe, r["camera"])
        fs = [training.rgbd(Path(k)) for k in (r["camera"][0]["path"], s["path"])]
        features = training.endpoint.describe(fs, long["planned"], r["camera"][1]["base"], 0., optics)
        report.append(r | dict(key=key, features_by_baseline=dict(short=features, long=long["features"]),
              measured_baselines_m=dict(short=short_m, long=long_m), short_view=s, signed_feature_time_ns=s["stamp"],
              planned=long["planned"], planned_stamp_ns=long["planned_stamp_ns"], optical_mm=long["optical_mm"],
              physical_mm=long["physical_mm"], contact=long["contact"], allowance_mm=long["allowance_mm"]))
    require_hashes(signed)
    counts = Counter(r["status"] for r in report)
    good = [r for r in report if r.get("features_by_baseline") and all(r["features_by_baseline"].values())]
    save(root / "verified_baselines.json", dict(schema=STUDY, inputs=signed, rows=report, counts=counts,
         groups=native["groups"], paired_closures=len(good), paired_trees=sorted({r["tree"] for r in good}),
         scope="One row per measured closure; paired images share the same outcome. Neither absence of a mask "
               "nor a pre-grasp veto is considered a physical miss."))
    print(json.dumps(dict(counts=counts, paired=len(good), by_tree=Counter(r["tree"] for r in good))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "source", "output", "optics"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=k == "root")
    p.add_argument("--job")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.source, a.root)
    else:
        bank.isolated()
        config = read(a.root / "protocol.json")
        if config.get("study") != STUDY or config["short_m"] != SHORT_M or config["long_m"] != bank.MID_M:
            raise ValueError("Use the registered paired contact data acquisition only")
        require_hashes(config["inputs"])
        if a.command == "record":
            with patch.object(bank, "__spec__", __spec__):
                bank.record(a.root, config, len(config["jobs"]))
        elif a.command == "worker":
            worker(config, a.job, a.output)
        else:
            audit(a.root, a.optics)
