"""Audit a frozen V88 rollout without treating a guarded open stroke as VLA authority."""

import argparse
import json
from pathlib import Path

from . import orchard_routed_mobile_transfer as study
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_guarded_handoff import ACTION_SOURCE


def distinguish(native):
    def verify(p, event, folder, journal):
        if event["policy"] == "SmolVLA":
            return native(p, event, folder, journal)
        if (event["policy"] != "CanonicalDepthGuard" or event["action"] != "ADVANCE" or
                event["guard_state"] != "pregrasp" or event.get("action_source") != ACTION_SOURCE or
                event.get("accepted") is not True or "active_adapter_sha256" in event):
            raise ValueError("Only the declared noncontact pregrasp permit can bypass the VLA vote")
        events = read(folder / "harvest.json")["events"]
        step = event["step"]
        permit = unique(events, "guarded_handoff_permit", step=step, model=event["model"])
        source = unique(events, "guarded_handoff_trigger", step=step, model=event["model"])
        if (not source or not permit or permit["contact_authority"] is not False or
                source["original_action"] != event["original_action"] or
                source["raw_vla"]["model_input"] != event["original_model_input"] or
                source["raw_vla"]["margin"] != event["original_margin"]):
            raise ValueError("The open stroke must preserve the rejected VLA vote and its independent permit")
        original = source["raw_vla"] | dict(guard_state="pregrasp", step=step, action=source["original_action"])
        path, vote = native(p, original, folder, journal)
        return path, dict(phase="pregrasp", action="ADVANCE", accepted=True, margin=None,
                          adapter=None, authority=ACTION_SOURCE, original_vla_vote=vote)
    return verify


def audit(root):
    signed = fingerprints([Path(__file__), Path(study.__file__), root / "roster.json"])
    verify = distinguish(study.check_input)
    rows = []
    for case in study.truth.cases(root):
        protocol = case / "protocol.json"
        p = read(protocol)
        j, = p["jobs"]
        run = study.out_path(j)
        receipt, log = run.with_suffix(".exit.json"), run.with_suffix(".log")
        signed |= p["inputs"] | j["inputs"] | fingerprints([protocol, receipt, log])
        result = dict(park=p["park_label"], arm=p["policy_arm"], run=str(run), process_exit=read(receipt)["code"])
        if not (run / "scene/terrain_spawn.json").is_file():
            if result["process_exit"] == 0:
                raise ValueError("A run without the isolated world receipt cannot succeed")
            rows.append(result | dict(full=False, status="before_verified_world", error="No terrain startup receipt"))
            continue
        out = case / "audited"
        verified, spawn = out / "verified.json", out / "spawn_verified.json"
        if not verified.is_file() or not spawn.is_file():
            study.terrain.audit(case, out)
        data = read(verified)
        signed |= data["inputs"] | read(spawn)["inputs"] | fingerprints([verified, spawn])
        row, = data["rows"]
        if row["job"] != j or Path(row["run"]) != run:
            raise ValueError("This evidence must come from the frozen job and actual drive")
        trace, journal = run / "harvest.json", run / "whole_task/routed_mobile_inputs.jsonl"
        events = read(trace)["events"] if trace.is_file() else []
        witnesses = [json.loads(l) for l in journal.read_text().splitlines()] if journal.is_file() else []
        phases = []
        for event in events:
            if event["event"] == "task_policy_step":
                path, phase = verify(p, event, run, witnesses)
                signed |= fingerprints([path])
                phases.append(phase)
        signs = (trace, journal, run / "whole_task/cylinder_center.jsonl", run / "closure_link_packets.json")
        signed |= fingerprints([path for path in signs if path.is_file()])
        status = row["stage"] if "stage" in row else row["phase"]
        choice = (row.get("handoff", {}).get("choice") or {}).get("label")
        result |= dict(full=row["full_task"], status=status, error=row.get("error"), choice=choice,
                       phases=phases, stages=row.get("stages"))
        if row["full_task"]:
            result |= study.custody(row, events, phases, run)
        rows.append(result)
    if [(r["park"], r["arm"]) for r in rows] != study.schedule():
        raise ValueError("A paired episode has been omitted or replaced")
    require_hashes(signed)
    source = root / "verified_mobile_transfer.json"
    save(source, dict(schema=study.SCHEMA, inputs=signed, rows=rows))
    counts = {r["park"] + "_" + r["arm"]: sum(p.get("authority") == ACTION_SOURCE for p in r.get("phases", []))
              for r in rows}
    save(root / "verified_guard_attribution.json", dict(inputs=fingerprints([source, Path(__file__)]),
         open_only_permits=counts, scope="An open-stroke permit is not VLA approval and cannot issue contact."))
    for row in rows:
        print(json.dumps({k: v for k, v in row.items() if k not in ("phases", "stages")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    audit(args.root)
