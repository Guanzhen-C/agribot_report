"""Recheck the new route with the existing bounded, unrestrained rest rule."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

from scipy.spatial.transform import Rotation

from . import orchard_native_contact_boundary as native
from . import orchard_radius_confirmation_arrivals as arrivals
from . import orchard_radius_route_review as routed
from . import orchard_station_hold as hold
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid


SCHEMA = "measured-new-park-adaptive-rest-v129"


def freeze(old, out):
    sources = [old / n for n in ("roster.json", "verified_trace_and_route.json", "verified_arrivals.json")]
    original, route, rest = map(read, sources)
    rows = rest["rows"]
    if (original.get("route_study") != routed.SCHEMA or route["schema"] != routed.SCHEMA or not route["selected"] or
            rest["schema"] != arrivals.SCHEMA or len(rows) != 2 or sum(r["passed"] for r in rows) != 1 or
            any(r["error"] or not r["force_supported"] or not r["evidence"] for r in rows) or
            all(r["evidence"]["rest"]["passed"] for r in rows)):
        raise ValueError("Both drives must reach, with a real remaining rest-window veto")
    signed = original["inputs"] | route["inputs"] | rest["inputs"] | fingerprints([
        *sources, Path(__file__), Path(hold.__file__), Path(native.__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    cases, files = [], []
    for r in original["cases"]:
        p = old / r["id"] / "protocol.json"
        original_cfg = read(p)
        row = r | dict(id=r["id"] + "_rest_wait")
        target = out / row["id"] / "protocol.json"
        target.parent.mkdir()
        save(target, original_cfg | dict(assignment=row, rest_study=SCHEMA, original=str(p),
             inputs=signed | original_cfg["inputs"] | fingerprints([p]), policy_rest=hold.REVISION))
        cases.append(row)
        files.append(target)
    save(out / "roster.json", original | dict(rest_study=SCHEMA, inputs=signed | fingerprints(files), cases=cases,
         scope="Same confirmed route from each original start. Wait up to the existing 4 sim s / 9 wall s for a "
               "strict one-second continuous stop, with zero drive and no parking lock or manipulation."))


def observed_rest(original):
    def arrived(self, name, target, previous, **options):
        pose = original(self, name, target, previous, **options)
        if name != hold.trial.PHASE:
            return pose
        self.event("radius_rest_wait_entered", target=target, reference=pose)
        window = hold.rest(self, target, pose)
        self.event("fixed_world_station_rechecked", phase=name, interval=window, evidence=self.report["events"][-1]["evidence"])
        return window["end_pose"]
    return arrived


def worker(case):
    from . import mobile_trial

    cfg = read(case / "protocol.json")
    old = read(Path(cfg["original"]))
    if (cfg.get("rest_study") != SCHEMA or cfg["paths"] != old["paths"] or cfg["policy_rest"] != hold.REVISION or
            cfg["park"] != old["park"] or cfg["assignment"]["mode"] != "legacy"):
        raise ValueError("Only the original measured rest window may be changed")
    with patch.object(mobile_trial.MobilePick, "arrived", observed_rest(mobile_trial.MobilePick.arrived)):
        arrivals.worker(case)


def inspect_window(run, assignment):
    mission = read(run / "mission.json")
    enter = unique(mission["events"], "radius_rest_wait_entered")
    accepted = unique(mission["events"], "fixed_world_station_rechecked", phase=hold.trial.PHASE)
    adaptive = unique(mission["events"], "adaptive_station_rest")
    if not accepted:
        return None, {}
    raw, hashes = run / "nav_truth.jsonl", fingerprints([run / "mission.json"])
    win = accepted["interval"]
    records = arrivals.TRANSFER.wheel.records(raw)
    native.replay_arrival(accepted, adaptive, records)
    grid = Grid.read(Path(mission["manifest"]["mobile_research"]["map"]["research_yaml"]))
    hull = footprint_rectangle(mission["manifest"]["mobile_research"]["map"]["footprint"], pad=.045)
    watched = [r for r in records if adaptive["start_of_wait_s"] <= r["sim_time_sec"] <= win["last_s"]]
    contacts = assignment["evidence"]["contacts"]
    if (not enter or enter["target"] != mission["manifest"]["mobile_research"]["park"] or
            win["end_pose"] != mission["parked_observed_base"] or mission["physical_can"] or assignment["error"] or
            not watched or not all(hold.within(r, enter["target"], enter["reference"], lambda p: grid.covers_footprint(p, hull))
                                   for r in watched) or not contacts["instrumented"] or contacts["unexpected"]):
        raise ValueError("A successful actual zero-drive, inside-map rest window cannot be reconstructed")
    trace = run / arrivals.witnessed.WITNESS
    law = read(run / "scene/rigid_wheel_witness.json")
    force = [r for r in arrivals.TRANSFER.wheel.records(trace) if win["first_s"] <= r["sim_ns"] * 1e-9 <= win["last_s"]]
    if len(force) < 45:
        return None, hashes | fingerprints([raw, trace, grid.path, grid.image_path])
    result = arrivals.witnessed.tire.summarize(force, law["mass_kg"] * law["gravity_mps2"])
    end = win["end_pose"]
    if (result["max_penetration_m"] > arrivals.witnessed.tangent.MAX_DEPTH_M or
            max(abs(a) for a in Rotation.from_quat(end[3:]).as_euler("xyz")[:2]) > .15):
        return None, hashes | fingerprints([raw, trace, grid.path, grid.image_path])
    return dict(wait_s=adaptive["wait_s"], interval=win, state=adaptive["evidence"], measured_force=result,
                position_error_m=math.dist(end[:2], enter["target"][:2])), hashes | fingerprints([raw, trace, grid.path, grid.image_path])


def audit(out):
    cfg = read(out / "roster.json")
    facts = out / "verified_fixed_window.json"
    arrivals.TRANSFER.audit(out, facts)
    data = read(facts)
    if cfg.get("rest_study") != SCHEMA or data["pending"] or len(data["rows"]) != 2:
        raise ValueError("Both newly registered trials must be preserved")
    signed = data["inputs"] | fingerprints([facts, Path(__file__)])
    result = []
    for r in data["rows"]:
        force, hashes = arrivals.witnessed.forces(out / r["id"], r)
        signed |= hashes
        state = None
        if force and force["available"] and r["evidence"] and not r["error"]:
            state, hashes = inspect_window(out / r["id"] / "trial", r)
            signed |= hashes
        result.append(r | dict(adaptive=state, fixed_passed=r["passed"], passed=state is not None))
    require_hashes(signed)
    report = out / "verified_adaptive_stop.json"
    save(report, dict(schema=SCHEMA, inputs=signed, rows=result, admitted=all(r["passed"] for r in result),
                      scope="Previously defined V86 rule. Passive actual stops; no camera, arm or closing authority yet."))
    if all(r["passed"] for r in result):
        a = result[0]
        source = Path(cfg["source_by_layout"][a["layout"]])
        template = read(source)
        tag = a["park_id"]
        row, = [r for r in template["rows"] if tag in r["parks"]]
        measured = [r["adaptive"]["interval"]["end_pose"] for r in result]
        folder = out / "measured" / a["layout"]
        folder.mkdir(exist_ok=False, parents=True)
        park = row["parks"][tag] | dict(base=measured[0], bases=measured)
        save(folder / "nominations.json", template | dict(study=arrivals.SCHEMA, inputs=template["inputs"] | signed | fingerprints([source, report]),
             rows=[row | dict(parks={tag: park}, selected={k: [t for t in v if t == tag] for k, v in row["selected"].items()})],
             scope="Front and exact-arm recheck on both actual adaptive stop poses."))
    print(json.dumps(dict(rows=[dict(id=r["id"], stop=r["passed"], wait=r["adaptive"] and r["adaptive"]["wait_s"],
                                        fixed=r["fixed_passed"], error=r["error"]) for r in result])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for name in ("source", "root"):
        p.add_argument("--" + name, required=name == "root", type=lambda v: Path(v).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.source, a.root)
    elif a.command == "record":
        with patch.object(arrivals.TRANSFER.wheel.runner, "__spec__", __spec__):
            arrivals.TRANSFER.wheel.runner.record(a.root, 2)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
