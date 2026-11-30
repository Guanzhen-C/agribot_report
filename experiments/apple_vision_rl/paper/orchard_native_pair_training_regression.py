"""Drive the known diagnostic park with the frozen, physically supervised rankers."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import orchard_baseline_consistent_contact_fit as fitted
from . import orchard_native_rank_disagreement as previous
from . import orchard_anchor_sim_clock as clock
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_match_plan import comparable


SCHEMA = "native-contact-training-regression-v117"
PARK = "t63009_003"
TREE = 63009
METHODS = (previous.CONTACT, fitted.CONSISTENT, fitted.CYLINDER)
LIVE, NATIVE = previous.LIVE, previous.NATIVE


def model_files(checkpoints):
    return [checkpoints / f"{mode}_{seed}.npz" for mode in fitted.MODES for seed in LIVE.endpoint.SEEDS]


def freeze(test, fit, root):
    prior, raw, lock = (test / n for n in ("verified_disagreements.json", "verified.json", "roster.json"))
    trained, folder = fit / "verified_fit.json", fit / "native_replay"
    declared, physical, paired, roster = map(read, (trained, prior, raw, lock))
    data = read(folder / "fit.json")
    label, = [r for r in physical["rows"] if r["park"] == PARK and r["eligible"]]
    if (physical["schema"] != previous.SCHEMA or not label["contrast"] or paired["pending"] or
            declared["schema"] != fitted.SCHEMA or TREE in data["trees"]):
        raise ValueError("Use only the preregistered, genuinely observed contrast for a new runtime regression")
    donor = test / f"{PARK}_discordant_0/protocol.json"
    cfg = read(donor)
    signed = declared["inputs"] | physical["inputs"] | cfg["inputs"] | fingerprints([
        prior, raw, lock, donor, trained, folder / "fit.json", *model_files(folder), Path(__file__),
        Path(fitted.__file__), Path(previous.__file__), Path(clock.__file__)])
    require_hashes(signed)
    root.mkdir(exist_ok=False, parents=True)
    cases, files = [], []
    for mode in METHODS:
        r = {k: cfg["case"][k] for k in ("park_id", "tree", "site", "layout", "mode", "fixture", "side", "bias_m", "trim_m", "policy")}
        row = r | dict(id=f"{PARK}_{mode}", selector=mode, sensor="rolling", source=str(donor))
        p = root / row["id"] / "protocol.json"
        p.parent.mkdir()
        save(p, cfg | dict(case=row, stage=SCHEMA, refit=str(folder), inputs=signed))
        cases.append(row)
        files.append(p)
    save(root / "roster.json", dict(schema=NATIVE.reference.SCHEMA, stage=SCHEMA,
         cases=cases, parks={PARK: roster["parks"][PARK]}, methods=list(METHODS), inputs=signed | fingerprints(files),
         scope="New cold executions of the diagnostic route and same action menu; live method decisions, never "
               "forced actions. This known development contrast cannot support a claim about new parks."))


def get_refit(folder, tree=TREE):
    info = read(folder / "fit.json")
    if tree in info["trees"] or info["seeds"] != list(LIVE.endpoint.SEEDS):
        raise ValueError("Use the V112 checkpoints fitted without the evaluated tree")
    heads = {k: [] for k in fitted.MODES}
    stats = None
    for mode in fitted.MODES:
        for seed in info["seeds"]:
            head = LIVE.endpoint.Endpoint().net.eval()
            with np.load(folder / f"{mode}_{seed}.npz", allow_pickle=False) as m:
                head.load_state_dict({k: torch.from_numpy(m[k]) for k in head.state_dict()})
                pair = m["mean"], m["scale"]
                if stats is None:
                    stats = tuple(torch.from_numpy(v) for v in pair)
                elif not all(np.array_equal(v, stored.numpy()) for v, stored in zip(pair, stats, strict=True)):
                    raise ValueError("All augmented fits must have the same training-only normalization")
            heads[mode].append(head)
    return heads, *stats, info["bias_mm"], info["width_mm"]


def ranked(original_rank, refit, park=PARK):
    def rank(p, frames, nominal, base, optics, original):
        mode = p["case"]["selector"]
        if mode not in (*METHODS, fitted.PLAIN) or p["case"]["park_id"] != park:
            raise ValueError("Neither the runtime roster nor shadow methods may be replaced")
        candidates, choice = original_rank(p, frames, nominal, base, optics, original)
        if mode == previous.CONTACT or not all(c["features"] is not None for c in candidates):
            return candidates, choice
        scores = [fitted.score(c, refit, original[0])[mode]["score"] for c in candidates]
        if len(scores) != 2 or not np.isfinite(scores).all():
            raise ValueError("New rankers must use the two actual checked reference-frame descriptors")
        for c, score in zip(candidates, scores, strict=True):
            c["score"] = score
        return candidates, int(np.argmax(scores)) if abs(scores[0] - scores[1]) > 1e-6 else None
    return rank


def worker(case):
    p = read(case / "protocol.json")
    if (p.get("stage") != SCHEMA or p["case"]["id"] != case.name or p["case"]["selector"] not in METHODS or
            p["case"]["tree"] != TREE or p["deadline_ns"] != [LIVE.T_SIM_NS, LIVE.T_WALL_NS]):
        raise ValueError("Only the registered known-park regression may use the trained contender")
    execute(case, p)


def execute(case, p, extra=()):
    import full_local
    from agribot_hil_apple.harvest import Harvester
    from . import approach_trial

    require_hashes(p["inputs"])
    torch.set_num_threads(2)
    stable = clock.causal.stability
    snapshot = clock.causal.causal_snapshot(stable.prepared_snapshot)(approach_trial.snapshot, case / "trial", "rolling")
    tree, park = (p["case"][k] for k in ("tree", "park_id"))
    refit = get_refit(Path(p["refit"]), tree)
    with ExitStack() as stack:
        for owner, key, value in ((NATIVE.reference, "MENU_M", tuple(p["trim_menu_m"])),
                                  (LIVE, "rank", ranked(LIVE.rank, refit, park)),
                                  (full_local, "managed", clock.research_observer(full_local.managed)),
                                  (Harvester, "observe", stable.tracked_observer(Harvester.observe)),
                                  (LIVE, "actor", stable.tracked_pose_factory(LIVE.actor)),
                                  (approach_trial, "snapshot", snapshot), *extra):
            stack.enter_context(patch.object(owner, key, value))
        NATIVE.worker(case)


def audit(root):
    verify(root, SCHEMA, METHODS, "verified_regression.json",
           "Independent cold physical executions at a previously used diagnostic tree. Same-frame shadows "
           "are not additional outcomes; a pre-close veto remains unlabelled.")


def verify(root, schema, methods, filename, scope):
    lock = root / "roster.json"
    p = read(lock)
    if p.get("stage") != schema or [r["selector"] for r in p["cases"]] != list(methods):
        raise ValueError("Retain every original runtime assignment")
    base = read(root / p["cases"][0]["id"] / "protocol.json")
    torch.set_num_threads(2)
    tree, park = (base["case"][k] for k in ("tree", "park_id"))
    refit = get_refit(Path(base["refit"]), tree)
    rank = ranked(LIVE.rank, refit, park)
    native_file = root / "verified_native.json"
    with patch.object(LIVE, "rank", rank):
        NATIVE.reference.audit(root, native_file)
    raw = read(native_file)
    if raw["pending"]:
        raise ValueError("A favourable prefix cannot stand in for the original set")
    previous.verify_stability(raw)
    original = LIVE.weights(base)
    optics = LIVE.load_fit(Path(read(Path(base["stationary"]))["calibration"]))
    rows, views = [], []
    for r in raw["rows"]:
        d = r.get("decision")
        choices = {}
        if d:
            images = [previous.PAIR.rgbd(Path(s)) for s in d["frames"]]
            views.append(images)
            for k in (*METHODS, fitted.PLAIN):
                cfg = base | dict(case=base["case"] | dict(selector=k))
                scores, chosen = rank(cfg, images, d["nominal"], d["base"], optics, original)
                choices[k] = dict(choice=chosen, score=[c.get("score") for c in scores])
        rows.append(dict(id=r["id"], selector=r["selector"], actual_choice=d["choice"] if d else None,
                         stage=r["decision_stage"], full=r["full"], contact=r["contact"], error=r["error"], shadow=choices))
    matched = len(views) == len(methods) and all(comparable(a["tcp"], a["base"], b["tcp"], b["base"])
        for camera in views[1:] for a, b in zip(views[0], camera, strict=True))
    proof = raw["inputs"] | fingerprints([native_file, lock, Path(__file__)])
    require_hashes(proof)
    save(root / filename, dict(schema=schema, inputs=proof, rows=rows, matched_pre_action=matched, scope=scope))
    print(json.dumps(dict(rows=[{k: v for k, v in r.items() if k != "shadow"} for r in rows], matched=matched)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "test", "fit"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=k == "root")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.test, a.fit, a.root)
    elif a.command == "record":
        with patch.object(NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            NATIVE.reference.tolerance.cross.record(a.root, len(METHODS))
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
