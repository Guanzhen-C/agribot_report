"""Acquire native contact contrasts within a preregistered, optically plausible menu."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_anchor_sim_clock as sim_clock
from . import orchard_native_action_pair as pair
from . import orchard_fixed_world_mobile as fixed
from . import orchard_station_hold as hold
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "native-optically-admitted-contact-boundary-v106"
MENU_M = (.00018, .00060)
SCREEN_MM = .37
NATIVE = pair.native
ARCHIVE = pair.archive
STABILITY = sim_clock.causal.stability
LIVE = NATIVE.reference.live


def predicted_pair(protocol, decision, fitted, optics):
    frames = [pair.rgbd(Path(file)) for file in decision["frames"]]
    candidates, choice = LIVE.rank(protocol | dict(trim_menu_m=list(MENU_M)), frames,
                                   decision["nominal"], decision["base"], optics, fitted)
    if choice is None or any(c["features"] is None or abs(c["features"]["surface_mm"]) > SCREEN_MM for c in candidates):
        raise ValueError("Both new candidates must be supported by the prior pre-action images")
    return dict(frames=decision["frames"], inputs=fingerprints(map(Path, decision["frames"])),
                optical_mm=[c["features"]["surface_mm"] for c in candidates],
                cylinder_mm=[c["features"]["cylinder_mm"] for c in candidates])


def freeze(mobile, timing, clock, out):
    import torch
    from . import approach_trial

    torch.set_num_threads(2)
    sources = [mobile / "roster.json", mobile / "verified.json", timing / "verified_native.json",
               clock / "verified_sim_clock.json"]
    roster, first, second, sync = map(read, sources)
    if (roster.get("development") != NATIVE.SCHEMA or any(r["pending"] for r in (first, second, sync)) or
            sync["schema"] != sim_clock.SCHEMA or len(sync["rows"]) != 4):
        raise ValueError("Require the completed independent development and timed observation comparisons")
    sensor = "rolling" if any(r["mode"] == "rolling" and r["anchors"] == 3 for r in sync["rows"]) else "stored"
    signed = (roster["inputs"] | first["inputs"] | second["inputs"] | sync["inputs"] |
              fingerprints([*sources, Path(__file__), Path(hold.__file__), Path(fixed.__file__),
                            Path(approach_trial.__file__), Path(pair.__file__)]))
    cases = [next(r for r in proof["rows"] if r["id"] == case and r["decision"] and r["full"])
             for proof, case in ((first, "t53010_001_learned_contact"), (second, "t63009_003_learned_contact_stored_1"))]
    bank = {}
    for source, row in zip((mobile, timing), cases, strict=True):
        config = source / row["id"] / "protocol.json"
        p = read(config)
        if p["bias_m"] != 0. or p["policy"] != pair.ROLE or tuple(p["trim_menu_m"]) != NATIVE.reference.MENU_M:
            raise ValueError("Do not move the original stem, fixture or pads")
        optic = LIVE.load_fit(Path(read(Path(p["stationary"]))["calibration"]))
        admission = predicted_pair(p, row["decision"], LIVE.weights(p), optic)
        bank[row["park_id"]] = config, p, admission
        signed |= p["inputs"] | admission["inputs"] | fingerprints([config])
    require_hashes(signed)
    out.mkdir(parents=True, exist_ok=False)
    rows, files = [], []
    for tag, action in pair.ASSIGNMENTS:
        source, base, admission = bank[tag]
        row = base["case"] | dict(id=f"{tag}_boundary_{action}", action_protocol=SCHEMA, assigned_action=action,
                                 assigned_trim_m=MENU_M[action], sensor=sensor, source=str(source))
        file = out / row["id"] / "protocol.json"
        file.parent.mkdir()
        save(file, base | dict(case=row, inputs=signed, trim_menu_m=list(MENU_M), boundary_screen=admission))
        rows.append(row)
        files.append(file)
    save(out / "roster.json", dict(schema=NATIVE.reference.SCHEMA, development=NATIVE.SCHEMA, intervention=SCHEMA,
         cases=rows, inputs=signed | fingerprints(files), parks={k: roster["parks"][k] for k in bank},
         methods=[pair.ROLE], screen_mm=SCREEN_MM, sensor=sensor,
         scope="Diagnostic action assignment, not a policy deployment. Original static scene, unrestrained stop, "
               "VLA votes, MoveIt and native final optical checks are mandatory before any closure."))
    print(json.dumps({k: x[2]["optical_mm"] for k, x in bank.items()}), flush=True)


def adaptive_arrival(original):
    def arrived(self, name, target, previous, **options):
        pose = original(self, name, target, previous, **options)
        if name != hold.trial.PHASE:
            return pose
        checkpoint = hold.rest(self, target, pose)
        evidence = self.report["events"][-1]["evidence"]
        self.event("fixed_world_station_rechecked", phase=name, evidence=evidence, interval=checkpoint)
        return checkpoint["end_pose"]
    return arrived


def replay_arrival(event, adaptive, raw):
    stop = event["interval"]
    last, opened = stop["last_s"], adaptive["start_of_wait_s"]
    wait = last - opened
    actual = hold.trial.settled([row for row in raw if opened <= row["sim_time_sec"] <= last], stop)
    if (not opened <= stop["first_s"] or last + 1e-9 < stop["first_s"] + hold.trial.WINDOW_S or
            not 0 < wait <= hold.WAIT_SIM_S or abs(wait - adaptive["wait_s"]) > 1e-9 or
            actual is None or actual != adaptive["evidence"] or actual != event["evidence"] or not actual["passed"]):
        raise ValueError("Independent zero-command arrival proof does not reproduce")


def worker(case):
    import full_local
    from agribot_hil_apple.harvest import Harvester
    from . import approach_trial

    p = read(case / "protocol.json")
    row = p["case"]
    if (row["id"] != case.name or row.get("action_protocol") != SCHEMA or p["policy"] != pair.ROLE or
            (row["park_id"], row["assigned_action"]) not in pair.ASSIGNMENTS or row["sensor"] not in ("stored", "rolling") or
            tuple(p["trim_menu_m"]) != MENU_M or p["deadline_ns"] != [8_000_000_000, 12_000_000_000]):
        raise ValueError("Use the frozen local comparison only")
    require_hashes(p["inputs"])
    raw, out = approach_trial.snapshot, case / "trial"
    with ExitStack() as stack:
        for owner, field, value in ((pair, "SCHEMA", SCHEMA), (NATIVE.reference, "MENU_M", MENU_M),
                                    (LIVE, "rank", pair.assigned_rank(LIVE.rank))):
            stack.enter_context(patch.object(owner, field, value))
        if row["park_id"] == pair.PARKS[0]:
            stack.enter_context(patch.object(fixed, "arrival", adaptive_arrival))
        if row["sensor"] == "rolling":
            stack.enter_context(patch.object(full_local, "managed", sim_clock.research_observer(full_local.managed)))
            stack.enter_context(patch.object(Harvester, "observe", STABILITY.tracked_observer(Harvester.observe)))
            stack.enter_context(patch.object(LIVE, "actor", STABILITY.tracked_pose_factory(LIVE.actor)))
            snapshot = sim_clock.causal.causal_snapshot(STABILITY.prepared_snapshot)(raw, out, "rolling")
        else:
            snapshot = ARCHIVE.timed_snapshot(raw, out, "stored")
        stack.enter_context(patch.object(approach_trial, "snapshot", snapshot))
        NATIVE.worker(case)


def audit(root):
    with patch.object(pair, "SCHEMA", SCHEMA):
        pair.audit(root, "verified")
    file, native = root / "verified.json", root / "verified_native.json"
    source = read(native)
    for r in source["rows"]:
        trial = Path(r["run"])
        harvest = trial / "harvest.json"
        events = read(harvest)["events"] if harvest.is_file() else []
        if r["sensor"] == "rolling":
            snapshots = ARCHIVE.raw_receipts(trial, events, "stored")
            receipts = [e for e in events if e["event"] == "native_shared_stability"]
            if (r.get("native_ramp") and len(receipts) != 3) or len(receipts) > len(snapshots):
                raise ValueError("The selected closure needs all three original synchronized snapshots")
            for a, b in zip(snapshots[:len(receipts)], receipts, strict=True):
                STABILITY.receipt(Path(a["path"]), b, a, "rolling")
        if r["park_id"] == pair.PARKS[0] and r.get("mobility") and r["mobility"].get("rest"):
            event = r["mobility"]["rest"]
            mission = read(trial / "mission.json")
            adaptive, = [e for e in mission["events"] if e["event"] == "adaptive_station_rest"]
            trace = trial / "nav_truth.jsonl"
            with trace.open() as f:
                raw = [json.loads(line) for line in f if line.endswith("\n")]
            replay_arrival(event, adaptive, raw)
    proof = read(file)
    save(root / "verified_boundary.json", proof | dict(menu_m=list(MENU_M), inputs=proof["inputs"] |
         fingerprints([file, native, Path(__file__)]), sensor=read(root / "roster.json")["sensor"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "mobile", "timing", "clock"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    p.add_argument("--limit", type=int, default=4)
    a = p.parse_args()
    if a.command == "freeze":
        if any(x is None for x in (a.mobile, a.timing, a.clock)):
            p.error("Require both original development data sources and the completed clock comparison")
        freeze(a.mobile, a.timing, a.clock, a.root)
    elif a.command == "record":
        with patch.object(NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            NATIVE.reference.tolerance.cross.record(a.root, a.limit)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
