"""Register new trees and acquire physical labels for a frozen, disjoint test."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from unittest.mock import patch

from scipy.spatial.transform import Rotation

from . import orchard_fragment_native_transfer as mentor
from . import orchard_radius_confirmation_sites as sites
from . import orchard_radius_frozen_rankers as geometry
from . import orchard_selective_contact_calibration as fit
from . import orchard_stem_radius_audit as decoder
from . import orchard_stem_radius_cross as cross
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "prospective-four-tree-stem-contact-holdout-v137"
STATIONS = ("t53003_000", "t63002_005", "t53005_001", "t63004_001")
RADII_MM = (1.60, 2.00)
OFFSETS_MM = (-.42, 0., .42)
PAIR = cross.base.pair
PRIMARY = dict(treatment=fit.SELECTIVE, control=geometry.UNBIASED, outcome="native_bilateral_pad",
               metric="paired_macro_tree_brier", missing="record_as_unscored_never_a_physical_miss")


def assignments(station):
    rng = random.Random(f"{SCHEMA}:{station['tree']}")
    sizes, offsets = list(RADII_MM), list(OFFSETS_MM)
    rng.shuffle(sizes)
    rng.shuffle(offsets)
    return [station | dict(id=f"{station['id']}_r{round(r*100):03d}", radius_mm=r,
            probes=[dict(index=i, lateral_mm=o) for i, o in enumerate(offsets)]) for r in sizes]


def prediction_lock(training, reference, legacy, optic):
    models = dict(selective=training / "verified_selective.json", mentor=reference / "frozen_fit.json",
                  geometry=legacy / "verified_frozen_fit.json", optics=optic)
    selected, earlier, baseline = map(read, (models[k] for k in ("selective", "mentor", "geometry")))
    if (selected["schema"], earlier["schema"], baseline["schema"]) != (fit.SCHEMA, mentor.SCHEMA, geometry.SCHEMA):
        raise ValueError("Expected the already completed development model and exact unregularized reference")
    full = Path(selected["frozen_full_fit"])
    plan_path, legacy_plan_path = training / "plan.json", legacy / "plan.json"
    plan, legacy_plan, calibration = map(read, (plan_path, legacy_plan_path, full / "calibration.json"))
    trained = set(calibration["trees"])
    if trained != set(earlier["training_trees"]) or trained != set(plan["heldout_trees"]):
        raise ValueError("The new and same-data controls must have the same development trees")
    seeds = fit.model.risk.endpoint.SEEDS
    selective_files = [full / "calibration.json", *(full / f"{mode}_{seed}.npz" for mode in fit.LEARNED for seed in seeds)]
    prior_files = [Path(earlier["fit"]) / f"{mode}_{seed}.npz" for mode in (fit.model.SINGLE, fit.model.PAIRED) for seed in seeds]
    for files, lock in ((selective_files, selected), (prior_files, earlier), ([legacy_plan_path], baseline)):
        manifest = fingerprints(files)
        if any(lock["inputs"].get(path) != digest for path, digest in manifest.items()):
            raise ValueError("A declared parameter snapshot is unsealed or has been modified")
    archive = selected["inputs"] | earlier["inputs"] | baseline["inputs"]
    code = [Path(__file__).with_name("orchard_confirm_selective_contacts.py"), Path(fit.__file__),
            Path(mentor.__file__), Path(geometry.__file__), Path(geometry.earlier.__file__),
            Path(fit.model.__file__), Path(fit.model.fragment.__file__), Path(fit.model.risk.endpoint.cylinder.__file__)]
    signed = fingerprints([*models.values(), plan_path, legacy_plan_path, *selective_files, *prior_files, *code])
    ignored = trained | set(plan["native_without_fitting"]) | set(legacy_plan["train_trees"])
    return {k: str(v) for k, v in models.items()}, signed, archive, ignored


def freeze(survey, training, chain_source, reference, legacy, optic, out):
    enumerated = survey / "verified_screen.json"
    declared, chain = map(read, (enumerated, chain_source))
    if declared["schema"] != sites.SCHEMA:
        raise ValueError("Only the earlier prescreened stations are admitted")
    predictions, signed, archive, excluded = prediction_lock(training, reference, legacy, optic)
    nominal = {r["park_id"]: r for r in declared["rows"]}
    archive |= declared["inputs"] | chain["inputs"]
    signed |= fingerprints([enumerated, chain_source, Path(chain["chain"]), Path(__file__),
                            Path(cross.__file__), Path(cross.base.__file__), Path(decoder.__file__),
                            Path(PAIR.__file__), Path(PAIR.bank.__file__), Path(PAIR.truth.__file__)])
    jobs = []
    for tag in STATIONS:
        chosen = nominal[tag]
        group = survey / chosen["layout"]
        source, observations = (group / name for name in ("nominations.json", "verified.json"))
        layout, arm = map(read, (source, observations))
        site, = [r for r in layout["rows"] if tag in r["parks"]]
        proof = arm["parks"][tag]
        if (not proof["robust_arm_pair"] or site["tree"] != proof["tree"] or site["site"] != proof["site"] or
                site["tree"] in excluded):
            raise ValueError("The held-out tree needs original arm evidence and may not contribute to fitting")
        pose = site["parks"][tag]["base"]
        heading = float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])
        archive |= layout["inputs"] | arm["inputs"]
        signed |= fingerprints([source, observations, Path(layout["catalogue"]), Path(proof["arm_proof"])])
        jobs += assignments(dict(id=tag, tree=site["tree"], layout=chosen["layout"], site=site["site"], split="test",
                                  park=[*pose[:2], heading], reference_pose=pose, catalogue=layout["catalogue"],
                                  science_scope="parked_native_pad_measurement_only"))
    require_hashes(archive | signed)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "protocol.json", dict(schema=PAIR.bank.SCHEMA, study=SCHEMA, inputs=signed, audit_inputs=archive,
         chain=chain["chain"], jobs=jobs,
         groups=dict(test=sorted({r["tree"] for r in jobs})), prediction_inputs=predictions, primary=PRIMARY,
         short_m=PAIR.SHORT_M, long_m=PAIR.bank.MID_M,
         radii_mm=RADII_MM, offsets_mm=OFFSETS_MM, scope="Prespecified disjoint trees in both layouts; no pose or plant "
         "outcome is an inference input. Only the target stem's radius changes in the private geometry; no "
         "VLA/mobile behavior or field morphology is inferred from a parked close."))
    print(json.dumps(dict(physical_attempts=sum(len(j["probes"]) for j in jobs), trees=STATIONS, radii=RADII_MM)), flush=True)


def audit(root, cfg, optic):
    if any(not (root / "attempts" / (j["id"] + ".json")).is_file() for j in cfg["jobs"]):
        raise ValueError("Keep and audit every original assignment before evaluating any effect")
    require_hashes(cfg["audit_inputs"])
    original = PAIR.training.bank_rows
    allowed = decoder.station_allowances(cfg)

    def physical_radius_decode(source, optics, hashes):
        hashes.update(fingerprints([Path(__file__), Path(decoder.__file__)]))
        result = []
        for allowance, group in decoder.rows_by_allowance(source, allowed).items():
            with patch.object(PAIR.training, "CORRIDOR_MM", allowance):
                result.extend(original(source | dict(rows=group), optics, hashes))
        return result

    with (patch.object(PAIR.training, "bank_rows", physical_radius_decode), patch.object(cross.base, "SCHEMA", SCHEMA)):
        cross.base.audit(root, optic)
    audited = read(root / "verified_baselines.json")
    if audited["schema"] != SCHEMA or len(audited["rows"]) != sum(len(j["probes"]) for j in cfg["jobs"]):
        raise ValueError("Do not omit a canceled or rejected action from test scoring")
    print(json.dumps(dict(assigned=len(audited["rows"]), stages=Counter(r["status"] for r in audited["rows"]))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "finish"))
    for name in ("root", "survey", "training", "chain", "reference", "legacy", "optics", "output"):
        p.add_argument("--" + name, required=name == "root", type=lambda v: Path(v).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    with sealed_hash_session():
        if a.command == "freeze":
            freeze(a.survey, a.training, a.chain, a.reference, a.legacy, a.optics, a.root)
        else:
            PAIR.bank.isolated()
            cfg = read(a.root / "protocol.json")
            if cfg["study"] != SCHEMA or cfg["radii_mm"] != list(RADII_MM) or cfg["offsets_mm"] != list(OFFSETS_MM):
                raise ValueError("No independent assignment may be substituted")
            require_hashes(cfg["inputs"])
            if a.command == "record":
                with patch.object(PAIR.bank, "__spec__", __spec__):
                    PAIR.bank.record(a.root, cfg, len(cfg["jobs"]))
            elif a.command == "worker":
                with patch.object(cross, "RADII_MM", RADII_MM):
                    cross.worker(cfg, a.job, a.output)
            else:
                from .orchard_confirm_selective_contacts import evaluate

                audit(a.root, cfg, Path(cfg["prediction_inputs"]["optics"]))
                evaluate(a.root, a.root / "verified_scores.json")
