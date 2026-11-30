"""Freeze an optical preference challenge without changing any native thresholds."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_gripper_tolerance_audit as proof
from . import orchard_gripper_tolerance_cross as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


REVISION = "optical-nearest-center-vs-real-pad-midline-v90"
BIAS_M = .00033
TRIMS_M = (.00006, .00030)


def freeze(parent, root):
    path = parent / "roster.json"
    prior = read(path)
    if prior["schema"] != study.SCHEMA:
        raise ValueError("Use the native jaw tolerance qualification")
    nominal, = [r for r in prior["cases"] if r["tree"] == 329 and r["bias_m"] == 0.]
    where = parent / nominal["id"]
    control, registered = None, read(where / "protocol.json")
    with patch.object(proof.native, "frames", proof.frames):
        control, inputs = proof.native.episode(where, nominal)
    witness = proof.physical(Path(control["run"]), control)
    if (not control["full"] or not witness or abs(witness["relative_error_m"]) > .00005 or
            not .00025 < control["optical_offset_m"] < .00038 or registered["study_mode"] != "mobile"):
        raise ValueError("Nominate the measured offset phenomenon before enrolling new contact trials")
    expected = [control["optical_offset_m"] - d for d in TRIMS_M]
    if max(map(abs, expected)) > study.measured.JAW_M - .00011:
        raise ValueError("Both preregistered alternatives need optical headroom in the nominal diagnostic")
    signed = prior["inputs"] | inputs | fingerprints([path, Path(__file__), Path(proof.__file__)])
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    cases, configs = [], []
    for repeat in (1, 2):
        for i, trim in enumerate(TRIMS_M[::(-1 if repeat == 2 else 1)]):
            ident = f"t329_{repeat}_{'low' if trim == min(TRIMS_M) else 'high'}"
            case = nominal | dict(id=ident, bias_m=BIAS_M, trim_m=trim, repeat=repeat)
            file = root / ident / "protocol.json"
            file.parent.mkdir()
            save(file, registered | dict(case=case, bias_m=BIAS_M, trim_m=trim, inputs=signed,
                 inversion_revision=REVISION, order=i))
            cases.append(case)
            configs.append(file)
    save(root / "roster.json", dict(schema=study.SCHEMA, inputs=signed | fingerprints(configs), cases=cases,
         revision=REVISION, parent=str(path), control_optical_m=control["optical_offset_m"],
         expected_only_from_nominal_optical_m=expected,
         scope="Post-nominal diagnostic, two cold matched repeats at one new simulated pad calibration. Optical "
               "favouring of the larger trim is a prediction, not measured contact. Original native gates are unchanged."))
    print(json.dumps(dict(order=[r["id"] for r in cases], expected_optical_mm=[v * 1000 for v in expected])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker"))
    for k in ("root", "parent"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=k == "root")
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.parent, args.root)
    elif args.command == "record":
        with patch.object(study.cross, "__spec__", __spec__):
            study.cross.record(args.root, 100)
    else:
        study.worker(args.root)
