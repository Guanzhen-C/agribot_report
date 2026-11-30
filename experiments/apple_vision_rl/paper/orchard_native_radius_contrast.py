"""Acquire native near-boundary contacts without replacing any execution guard."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

from . import orchard_native_radius_comparison as trial
from . import orchard_contact_truth as mechanics
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_match_plan import comparable


SCHEMA = "registered-native-radius-contact-contrast-v132"
ORDER = ((1.65, 1), (1.65, 0), (1.95, 0), (1.95, 1))
TRIMS_UM = (480, 460, 440, 420, 400, 380)
CENTER_M = trial.MENU_M[0]
SCREEN_MM = trial.boundary.SCREEN_MM
PAD_MATCH_MM = .025


def supported(candidates):
    return len(candidates) == 2 and all(r.get("features") is not None and
                    math.isfinite(r["features"]["surface_mm"]) and abs(r["features"]["surface_mm"]) <= SCREEN_MM
                    for r in candidates)


def choose_grid(replays):
    if not replays:
        raise ValueError("No independently sourced two-frame input")
    for trim, fits in replays:
        if fits and all(supported(r) for r in fits):
            return trim
    raise ValueError("No prospective trim satisfies the original pre-action geometry bound")


def freeze(previous, out):
    import torch

    lock, native, outcome = (previous / n for n in ("roster.json", "verified_native.json", "verified_comparison.json"))
    p, raw, verified = map(read, (lock, native, outcome))
    if (p.get("stage") != trial.SCHEMA or verified["schema"] != trial.SCHEMA or raw["pending"] or
            len(raw["rows"]) != len(ORDER) or any(not r["full"] or not r["decision"] or r["decision"]["choice"] != 0
                                                 for r in raw["rows"])):
        raise ValueError("Use all original two-candidate inputs, none of which executed the edge action")
    first = previous / raw["rows"][0]["id"] / "protocol.json"
    settings_path = Path(read(first)["radius_fit"])
    settings = read(settings_path)
    signed = raw["inputs"] | p["inputs"] | verified["inputs"] | settings["inputs"] | fingerprints([
        lock, native, outcome, settings_path, Path(__file__), Path(mechanics.__file__)])
    require_hashes(signed)
    torch.set_num_threads(2)
    rank = trial.scoring.ranker(trial.scoring.models.load_interval(Path(settings["fitted"])), settings["calibration"])
    cached = []
    for old in raw["rows"]:
        pfile = previous / old["id"] / "protocol.json"
        cfg = read(pfile)
        station = Path(cfg["stationary"])
        optics = trial.LIVE.load_fit(Path(read(station)["calibration"])) if not cached else cached[0][-1]
        d = old["decision"]
        frames = [trial.LIVE.rgbd(Path(f)) for f in d["frames"]]
        cached.append((old["id"], cfg, d, frames, optics))
        signed |= fingerprints([pfile, station, *map(Path, d["frames"])])
    score_map, before = [], []
    for lateral_um in TRIMS_UM:
        width = lateral_um * 1e-6
        fits = []
        for id_, c, d, frames, optics in cached:
            values, _ = rank(c | dict(trim_menu_m=[CENTER_M, width]), frames, d["nominal"], d["base"], optics, None)
            fits.append(values)
            before.append(dict(source=id_, trim_m=width, supported=supported(values), scores=values))
        score_map.append((width, fits))
    lateral = choose_grid(score_map)
    out.mkdir(exist_ok=False, parents=True)
    preflight = out / "pre_action_screen.json"
    save(preflight, dict(schema=SCHEMA, inputs=signed, rows=before, selected_lateral_m=lateral, screen_mm=SCREEN_MM,
         scope="Largest common positive shift inside the existing optical screen. Geometry and two previous "
               "pre-action images only. No edge-contact result is involved."))
    source = {(r["radius_mm"], r["selector"]): previous / r["id"] / "protocol.json" for r in p["cases"]}
    signed |= fingerprints([preflight])
    cases, files = [], []
    for width, action in ORDER:
        case_file = source[(width, trial.CONTROL)]
        donor = read(case_file)
        row = donor["case"] | dict(id=f"{donor['case']['park_id']}_{round(width*100)}_assigned_{action}",
             assigned_action=action, assigned_trim_m=(CENTER_M, lateral)[action], action_protocol=SCHEMA)
        parent = out / row["id"]
        parent.mkdir()
        target = parent / "protocol.json"
        save(target, donor | dict(stage=SCHEMA, case=row, trim_menu_m=[CENTER_M, lateral],
                                  inputs=signed | donor["inputs"] | fingerprints([case_file])))
        files.append(target)
        cases.append(row)
    save(out / "roster.json", p | dict(stage=SCHEMA, inputs=signed | fingerprints(files), cases=cases,
         trim_menu_m=[CENTER_M, lateral], scope="Separate diagnostic permission for the predefined action. Both "
               "original open-jaw plans, VLA action, fresh views, measured pose, final depth, simultaneous pad "
               "evidence and fruit custody still apply. Predicted ranking never supplies a physical label."))
    print(json.dumps(dict(lateral_mm=lateral*1000., arms=len(cases))), flush=True)


def checked(directory, roster):
    row, = [r for r in roster["cases"] if r["id"] == directory.name]
    cfg = read(directory / "protocol.json")
    menu = roster["trim_menu_m"]
    if (roster.get("stage") != SCHEMA or [(r["radius_mm"], r["assigned_action"]) for r in roster["cases"]] != list(ORDER) or
            cfg["stage"] != SCHEMA or cfg["case"] != row or cfg["trim_menu_m"] != menu or
            row["assigned_trim_m"] != menu[row["assigned_action"]] or cfg["radius_mm"] != row["radius_mm"] or
            cfg["side"] != trial.FORWARD or cfg["deadline_ns"] != [trial.LIVE.T_SIM_NS, trial.LIVE.T_WALL_NS]):
        raise ValueError("Do not substitute the registered endpoint, hidden radius or unchanged native guards")
    require_hashes(cfg["inputs"])
    return cfg


def assigned_rank(original):
    def factory(fitted, calibration):
        score = original(fitted, calibration)

        def rank(cfg, frames, nominal, base, optics, unused):
            row = cfg["case"]
            if row["action_protocol"] != SCHEMA or (row["radius_mm"], row["assigned_action"]) not in ORDER:
                raise ValueError("A reported assignment is not authorized by the private native protocol")
            candidates, normal = score(cfg, frames, nominal, base, optics, unused)
            i = row["assigned_action"]
            if len(candidates) != 2 or candidates[i]["trim_m"] != row["assigned_trim_m"]:
                raise ValueError("The original open tool routes do not match their signed offsets")
            return candidates, i if normal is not None and supported(candidates) else None
        return rank
    return factory


def audited_groups(rows):
    captures = {}
    for action in (0, 1):
        a, b = sorted((r for r in rows if r["action"] == action), key=lambda r: r["radius_mm"])
        matched = bool(a["pose"] and b["pose"] and all(comparable(x["tcp"], x["base"], y["tcp"], y["base"])
                        for x, y in zip(a["pose"], b["pose"], strict=True)))
        gap = abs(a["offset_mm"] - b["offset_mm"]) if a["offset_mm"] is not None and b["offset_mm"] is not None else None
        captures[str(action)] = dict(ids=[a["id"], b["id"]], both_mechanical=gap is not None and gap <= PAD_MATCH_MM,
             relative_pad_gap_mm=gap, matched_views=matched, contrast=bool(gap is not None and gap <= PAD_MATCH_MM and
                     a["contact"] is not None and b["contact"] is not None and a["contact"] != b["contact"]))
    return captures


def audit(out):
    trial.audit(out)
    report, lock = out / "verified_native.json", out / "roster.json"
    native = read(report)
    require_hashes(native["inputs"])
    signed = native["inputs"] | fingerprints([report, lock, out / "verified_comparison.json", Path(__file__)])
    rows = []
    for r in native["rows"]:
        d, physical = r.get("decision"), r.get("physical")
        action, offset, pose, scores = r["assigned_action"], None, [], {}
        if d:
            if d["choice"] is not None and d["choice"] != action:
                raise ValueError("Executed a different diagnostic action")
            f = list(map(Path, d["frames"]))
            pose = [{k: v[k] for k in ("tcp", "base", "stamp")} for v in map(trial.LIVE.rgbd, f)]
            scores = d["candidates"][action].get("scores", {})
            signed |= fingerprints(f)
        if physical:
            offset = 1000. * physical["relative_error_m"]
            if not r["optical"] or not d or d["choice"] != action:
                raise ValueError("Physical labels must come from allowed original terminal motion")
        rows.append(dict(id=r["id"], action=action, radius_mm=r["radius_mm"], contact=r["contact"], full=r["full"],
                         stage=r["decision_stage"], offset_mm=offset, pose=pose, scores=scores, error=r["error"]))
    witness = audited_groups(rows)
    scored = [r for r in rows if r["contact"] is not None and r["scores"]]
    brier = {mode: sum((r["scores"][mode] - r["contact"]) ** 2 for r in scored) / len(scored)
             for mode in trial.scoring.METHODS} if scored else {}
    require_hashes(signed)
    save(out / "verified_contact_contrast.json", dict(schema=SCHEMA, inputs=signed, rows=rows, measured=witness,
         scored_executed=len(scored), descriptive_brier=brier, pad_match_mm=PAD_MATCH_MM,
         scope="A mechanical size contrast is separate from matched camera input or a policy superiority result. "
               "No label for rejected or unexecuted actions. All scores are for physically attempted alternatives."))
    print(json.dumps(dict(witness=witness, scored=len(scored), brier=brier)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "previous"):
        p.add_argument("--" + k, required=k == "root", type=lambda x: Path(x).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.previous, a.root)
    elif a.command == "record":
        with patch.object(trial.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            trial.NATIVE.reference.tolerance.cross.record(a.root, len(ORDER))
    else:
        with (patch.object(trial, "verify_case", checked), patch.object(trial, "SCHEMA", SCHEMA),
              patch.object(trial.scoring, "ranker", assigned_rank(trial.scoring.ranker))):
            (trial.worker if a.command == "worker" else audit)(a.root)
