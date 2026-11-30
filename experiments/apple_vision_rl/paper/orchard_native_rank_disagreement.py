"""Observe both native outcomes where frozen contact and cylinder ranks disagree."""

import argparse
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import orchard_native_contact_boundary as boundary
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "prospective-native-rank-disagreement-v108"
LIVE, NATIVE, PAIR = boundary.LIVE, boundary.NATIVE, boundary.pair
GRID_UM = tuple(range(-240, 601, 40))
NEAR_BOUNDARY_UM = 480
MIN_SEPARATION_UM = 200
MIN_SCORE_GAP = .02
HISTORY = (
    ("20261122_native_contact_reissue_v107", "verified_native.json", "t53010_001_reissue_0"),
    ("20261122_native_contact_boundary_v106", "verified_native.json", "t63009_003_boundary_0"),
    ("20261122_measured_stop_arm_screen_v98/native_mobile", "verified.json", "t53006_000_calibrated_cylinder"),
)
CONTACT, GEOMETRY = "learned_contact", "calibrated_cylinder"


def select(rows):
    accepted = [r for r in rows if r.get("features") is not None and
                abs(r["features"]["surface_mm"]) <= boundary.SCREEN_MM]
    pairs = []
    for a, b in itertools.combinations(accepted, 2):
        separation = b["um"] - a["um"]
        if separation < MIN_SEPARATION_UM or max(abs(a["um"]), abs(b["um"])) < NEAR_BOUNDARY_UM:
            continue
        delta = [a[k] - b[k] for k in (CONTACT, GEOMETRY)]
        gap = min(map(abs, delta))
        if delta[0] * delta[1] < 0 and gap >= MIN_SCORE_GAP:
            pairs.append((gap, separation, -a["um"], -b["um"], (a, b)))
    return max(pairs, key=lambda r: r[:4])[-1] if pairs else None


def preview(protocol, d):
    frames = [PAIR.rgbd(Path(k)) for k in d["frames"]]
    if len(frames) != 2 or max(f["stamp"] for f in frames) >= d["decision_stamp_ns"]:
        raise ValueError("Only the two actual frames available before the historical decision may screen an assignment")
    optic = LIVE.load_fit(Path(read(Path(protocol["stationary"]))["calibration"]))
    fitted, width = LIVE.weights(protocol)
    rows = []
    for offset in GRID_UM:
        target = LIVE.reference.shifted_terminal(d["nominal"], offset / 1e6)
        x = LIVE.endpoint.describe(frames, target, d["base"], 0., optic)
        rows.append(dict(um=offset, features=x))
    observed = [r for r in rows if r["features"] is not None]
    if observed:
        scores = np.mean([[r["score"] for r in LIVE.endpoint.predict(observed, run, "contact", calibrated=True)]
                          for run in fitted["contact"]], axis=0)
        geometry = LIVE.baseline(observed, "cylinder_mm", width, True)
        for r, l, g in zip(observed, scores, geometry, strict=True):
            if not np.isfinite([l, g]).all():
                raise ValueError("Nonfinite shadow score")
            r.update({CONTACT: float(l), GEOMETRY: float(g)})
    chosen = select(rows)
    return dict(frames=d["frames"], nominal=d["nominal"], base=d["base"], candidate_grid=rows,
                selected_um=[r["um"] for r in chosen] if chosen else None)


def freeze(bank, out):
    torch.set_num_threads(2)
    clock = bank / "20261122_native_sim_clock_v105/verified_sim_clock.json"
    sync = read(clock)
    if sync["pending"] or not any(r["mode"] == "rolling" and r["anchors"] == 3 for r in sync["rows"]):
        raise ValueError("Use the validated synchronization and all original terminal gates")
    signed = sync["inputs"] | fingerprints([clock, Path(__file__), Path(boundary.__file__), Path(PAIR.__file__)])
    parks, donors, screening = {}, {}, {}
    for dirname, evidence, case_name in HISTORY:
        folder = bank / dirname
        raw, lock, donorspec = folder / evidence, folder / "roster.json", folder / case_name / "protocol.json"
        info, roster, protocol = map(read, (raw, lock, donorspec))
        r, = [row for row in info["rows"] if row["id"] == case_name]
        tag = r["park_id"]
        if (info["pending"] or roster.get("development") != NATIVE.SCHEMA or r["fixture"] != "natural" or
                protocol["bias_m"] != 0. or protocol["study_mode"] != "mobile" or not r.get("decision") or
                tag in donors or protocol["case"]["id"] != case_name):
            raise ValueError("Use separate development trees in the original scene and zero calibration")
        pre = preview(protocol, r["decision"])
        signed |= info["inputs"] | roster["inputs"] | protocol["inputs"] | fingerprints([
            raw, lock, donorspec, *map(Path, pre["frames"])])
        screening[tag] = pre | dict(source=str(donorspec))
        parks[tag] = roster["parks"][tag]
        donors[tag] = protocol
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    scores = out / "historical_screen.json"
    save(scores, dict(schema=SCHEMA, inputs=signed, parks=screening, grid_um=GRID_UM,
                      scope="Only immutable pre-terminal frames, measured registration and frozen model predictions. "
                            "No physical outcome or final image participates in the new candidate selection."))
    signed |= fingerprints([scores])
    cases, files = [], []
    for i, (tag, pre) in enumerate(screening.items()):
        if pre["selected_um"] is None:
            continue
        protocol = donors[tag]
        menu = [m / 1e6 for m in pre["selected_um"]]
        order = (0, 1) if i % 2 == 0 else (1, 0)
        for index in order:
            r = protocol["case"] | dict(id=f"{tag}_discordant_{index}", policy=CONTACT, action_protocol=SCHEMA,
                                        assigned_action=index, assigned_trim_m=menu[index], sensor="rolling",
                                        source=pre["source"])
            path = out / r["id"] / "protocol.json"
            path.parent.mkdir()
            save(path, protocol | dict(case=r, policy=CONTACT, trim_menu_m=menu, inputs=signed,
                                       deadline_ns=[LIVE.T_SIM_NS, LIVE.T_WALL_NS]))
            files.append(path)
            cases.append(r)
    save(out / "roster.json", dict(schema=NATIVE.reference.SCHEMA, development=NATIVE.SCHEMA, intervention=SCHEMA,
         parks=parks, cases=cases, methods=[CONTACT], inputs=signed | fingerprints(files), screen=str(scores),
         scope="Diagnostic action assignments, not method-guided rollouts or unbiased orchard sampling. "
               "No threshold changes or contact imputation for pre-close vetoes."))
    print(json.dumps({tag: p["selected_um"] for tag, p in screening.items()}), flush=True)


def schedule(roster):
    screen = read(Path(roster["screen"]))
    if roster.get("intervention") != SCHEMA or screen.get("schema") != SCHEMA:
        raise ValueError("Only run the locked disagreement batch")
    expected, chosen = [], {}
    for i, (tag, p) in enumerate(screen["parks"].items()):
        values = select(p["candidate_grid"])
        um = [v["um"] for v in values] if values else None
        if um != p["selected_um"]:
            raise ValueError("The predeclared selection no longer reproduces")
        if um is not None:
            chosen[tag] = tuple(m / 1e6 for m in um)
            expected.extend((tag, j) for j in ((0, 1) if i % 2 == 0 else (1, 0)))
    if [(r["park_id"], r["assigned_action"]) for r in roster["cases"]] != expected:
        raise ValueError("The original assignment order cannot be changed")
    return expected, chosen


def worker(case):
    roster = read(case.parent / "roster.json")
    order, chosen = schedule(roster)
    expected, = [r for r in roster["cases"] if r["id"] == case.name]
    cfg = read(case / "protocol.json")
    menu = chosen[expected["park_id"]]
    if cfg["case"] != expected or tuple(cfg["trim_menu_m"]) != menu or expected["assigned_trim_m"] != menu[expected["assigned_action"]]:
        raise ValueError("Native runner must execute the same registered candidate pair")
    with (patch.object(boundary, "SCHEMA", SCHEMA), patch.object(boundary, "MENU_M", menu),
          patch.object(PAIR, "ASSIGNMENTS", tuple(order))):
        boundary.worker(case)


def comparison(p):
    outcomes = {r["action"]: r["contact"] for r in p["rows"]}
    observed = []
    for r in p["rows"]:
        picks = [r["shown_shadow"].get(m, {}).get("option") for m in (CONTACT, GEOMETRY)]
        effect = None
        if (p["both_contacts_observed"] and len(outcomes) == 2 and set(outcomes.values()) <= {True, False} and
                all(j in outcomes for j in picks)):
            effect = int(outcomes[picks[0]]) - int(outcomes[picks[1]])
        observed.append(dict(frame_run=r["id"], contact=picks[0], geometry=picks[1], contact_minus_geometry=effect))
    same = len(observed) == 2 and all(observed[0][k] == observed[1][k] for k in ("contact", "geometry"))
    return dict(park=p["park"], eligible=p["both_contacts_observed"], contrast=p["contact_contrast"],
                replay=observed, independently_paired_effect=observed[0]["contact_minus_geometry"] if same else None)


def verify_stability(native):
    for r in native["rows"]:
        trial = Path(r["run"])
        h = trial / "harvest.json"
        events = read(h)["events"] if h.is_file() else []
        anchors = boundary.ARCHIVE.raw_receipts(trial, events, "stored")
        proofs = [e for e in events if e["event"] == "native_shared_stability"]
        if (len(proofs) > len(anchors) or len(anchors) - len(proofs) > 1 or
                (r.get("decision") and len(proofs) < 2) or (r.get("native_ramp") and len(proofs) != 3)):
            raise ValueError("A native decision or closure must retain its current sensor proof")
        for a, b in zip(anchors[:len(proofs)], proofs, strict=True):
            boundary.STABILITY.receipt(Path(a["path"]), b, a, "rolling")
        if r["park_id"] == PAIR.PARKS[0] and r.get("mobility") and r["mobility"].get("rest"):
            mission = read(trial / "mission.json")
            adaptive, = [e for e in mission["events"] if e["event"] == "adaptive_station_rest"]
            with (trial / "nav_truth.jsonl").open() as f:
                boundary.replay_arrival(r["mobility"]["rest"], adaptive, [json.loads(l) for l in f if l.endswith("\n")])


def audit(root):
    roster = read(root / "roster.json")
    order, chosen = schedule(roster)
    require_hashes(roster["inputs"])
    with patch.object(PAIR, "SCHEMA", SCHEMA), patch.object(PAIR, "ASSIGNMENTS", tuple(order)):
        PAIR.audit(root, "verified")
    native, pairs = root / "verified_native.json", root / "verified.json"
    verify_stability(read(native))
    joined = read(pairs)
    report = [comparison(p) for p in joined["pairs"]]
    save(root / "verified_disagreements.json", dict(schema=SCHEMA, menus_m=chosen, rows=report, pending=joined["pending"],
         inputs=joined["inputs"] | fingerprints([native, pairs, Path(__file__)]),
         scope="One independent contrast per physically paired park; two before-action recordings are checks of "
               "same-input ranking consistency, not independent outcomes. No closure means no contact label."))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    p.add_argument("--root", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--bank", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        if a.bank is None:
            p.error("Use the local native research acquisition bank")
        freeze(a.bank, a.root)
    elif a.command == "record":
        roster = read(a.root / "roster.json")
        require_hashes(roster["inputs"])
        order, _ = schedule(roster)
        with patch.object(NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            NATIVE.reference.tolerance.cross.record(a.root, len(order))
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
