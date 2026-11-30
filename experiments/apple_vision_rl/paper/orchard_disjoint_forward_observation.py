"""Repeat a pre-ranking trajectory-budget veto using the original forward view."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_disjoint_live_contact_comparison as trial
from . import orchard_anchor_route_bank as routes
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "disjoint-forward-two-anchors-v119"
ROLE = "forward"


def freeze(observed, out):
    lock = observed / "roster.json"
    result = observed / "verified_native.json"
    final = observed / "verified_physics_and_rank.json"
    roster, native, study = map(read, (lock, result, final))
    if (roster.get("stage") != trial.SCHEMA or study["schema"] != trial.SCHEMA or native["pending"] or
            [r["selector"] for r in native["rows"]] != list(trial.METHODS) or
            any(r.get("native_ramp") or r.get("decision") for r in native["rows"]) or ROLE not in routes.MENU):
        raise ValueError("Only correct common pre-ranking timing; do not adapt after any observed outcome")
    signed = roster["inputs"] | native["inputs"] | study["inputs"] | fingerprints([lock, result, final, Path(__file__), Path(routes.__file__)])
    budgets = []
    for r in native["rows"]:
        trace = Path(r["run"]) / "harvest.json"
        events = read(trace)["events"] if trace.is_file() else []
        rejected = [e for e in events if e["event"] == "native_observation_budget" and e["segment"] == -1 and e["slack_s"] < 0.]
        if rejected:
            signed |= fingerprints([trace])
            budgets += [dict(id=r["id"], forecast_s=e["reserve_s"], allowed_s=routes.T_SIM_NS * 1e-9) for e in rejected]
    if not budgets:
        raise ValueError("Need actual evidence of the original approach time forecast veto")
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    files, locked = [], []
    for r in roster["cases"]:
        before = observed / r["id"] / "protocol.json"
        prev = read(before)
        if prev["side"] != trial.NATIVE.reference.SIDE or prev["case"] != r or prev["deadline_ns"] != [routes.T_SIM_NS, routes.T_WALL_NS]:
            raise ValueError("Use the original matched scope and unchanged observations horizon")
        row = r | dict(side=ROLE, reissued_from=str(before))
        file = out / row["id"] / "protocol.json"
        file.parent.mkdir()
        save(file, prev | dict(case=row, side=ROLE, forced_view=ROLE, stage=SCHEMA,
                              inputs=signed | prev["inputs"] | fingerprints([before])))
        files.append(file)
        locked.append(row)
    save(out / "roster.json", roster | dict(stage=SCHEMA, cases=locked, inputs=signed | fingerprints(files),
         budgets=budgets, scope="The original forward branch gives two early exposures separated by the same 18 mm. "
         "No change to the physical pose, contact, vote, collision or time gates. No ranking inputs or outcomes "
         "from this park entered any model fit."))
    print(json.dumps(budgets), flush=True)


def worker(case):
    p = read(case / "protocol.json")
    if p["side"] != ROLE or p["forced_view"] != ROLE or p["case"]["side"] != ROLE:
        raise ValueError("Only the direct original two-view branch may run")
    with patch.object(trial, "SCHEMA", SCHEMA):
        trial.worker(case)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "observed"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=k == "root")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.observed, a.root)
    elif a.command == "record":
        with patch.object(trial.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            trial.NATIVE.reference.tolerance.cross.record(a.root, len(trial.METHODS))
    elif a.command == "worker":
        worker(a.root)
    else:
        with patch.object(trial, "SCHEMA", SCHEMA):
            trial.audit(a.root)
