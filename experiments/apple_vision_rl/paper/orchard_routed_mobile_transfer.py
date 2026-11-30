"""Test two observation selectors and a routed close expert on matched driven parks."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import orchard_capture_reserve_study as reserve, orchard_close_phase_adapter as routed
from . import orchard_contact_truth as truth, orchard_cylindrical_center_live as cylinder
from . import orchard_depth_edge_control as edge, orchard_guarded_mobile as guard
from . import orchard_terrain_spawn_diagnostic as terrain
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_oblique_mobile import METHOD, out_path


SCHEMA = "paired-driven-park-phase-expert-v88"
PARKS = ("shallower_park", "wider_park")
ARMS = ("edge_geometry", "edge_learned", "phase_learned")
SELECTOR = dict(zip(ARMS, ("geometry", "learned", "learned")))
REQUIRED_ACTIONS = ("CLOSE", "DETACH", "MOVE_TO_TRAY", "RELEASE", "STOW", "FINISH")


def schedule():
    return [(park, arm) for i, park in enumerate(PARKS) for arm in ARMS[::(-1 if i else 1)]]


def freeze(previous, phase, root):
    prior_roster = previous / "roster.json"
    phase_cfg = phase / "protocol.json"
    phase_result = phase / "verified_phase_adapter.json"
    a, b = map(read, (phase_cfg, phase_result))
    if a["close_phase_revision"] != routed.REVISION or not any(r["complete"] for r in b["rows"]):
        raise ValueError("The tracked expert has no prior stationary result under the native phase gates")
    known = {p.name: p for p in truth.cases(previous)}
    if set(known) != set(PARKS):
        raise ValueError("Reissue exactly the two measured parks, including attempted failures")
    shared = a["inputs"] | b["inputs"] | fingerprints([
        Path(__file__), phase_cfg, phase_result, prior_roster, Path(a["close_adapter"]),
    ])
    entries = {}
    for park in PARKS:
        where = known[park]
        source, proven = where / "protocol.json", where / "audited/verified.json"
        p, verification = map(read, (source, proven))
        j, = p["jobs"]
        r, = verification["rows"]
        if (p["cylinder_schema"] != cylinder.SCHEMA or p["adapter"] != a["adapter"] or
                not r["full_task"] or r["job"] != j or not r["mobile"]["cargo"]["inside"] or
                r["mobile"]["binding"]["site"] != j["site"] or j["role"] != "learned"):
            raise ValueError("Both matched parks must have prior simulated contact, custody and loaded departure")
        old = Path(j["branch"])
        leaf = Path(f"tree_{j['tree']:03d}") / METHOD
        files = (old / "comparison.json", old / leaf / "cohort.json", old / leaf / "trial.json")
        c, h, t = map(read, files)
        locks = shared | p["inputs"] | verification["inputs"] | fingerprints([source, proven, *files])
        require_hashes(locks | t["inputs"] | c["inputs"])
        entries[park] = (p, j, old.name, leaf, c, h, t, locks)
    park_ids = [(v[0]["jobs"][0]["tree"], v[0]["jobs"][0]["site"], v[0]["model"]) for v in entries.values()]
    if park_ids[0] != park_ids[1] or entries[PARKS[0]][0]["park"] == entries[PARKS[1]][0]["park"]:
        raise ValueError("Do not conflate different fruit, different learned selectors or the same station")

    root.mkdir(parents=True, exist_ok=False)
    protocols = []
    for park, arm in schedule():
        p, j, mode, leaf, c, h, t, locks = entries[park]
        ident = f"{park}_{arm}"
        case = root / ident
        branch = case / mode
        (branch / leaf).mkdir(parents=True)
        new = branch / "comparison.json", branch / leaf / "cohort.json", branch / leaf / "trial.json"
        save(new[0], c | dict(inputs=c["inputs"] | locks, guarded_role=SELECTOR[arm]))
        save(new[1], h)
        save(new[2], t | dict(inputs=t["inputs"] | locks | fingerprints(new[:2])))
        protocol = case / "protocol.json"
        job = j | dict(id=ident, branch=str(branch), role=SELECTOR[arm], inputs=fingerprints(new))
        save(protocol, p | dict(inputs=locks, jobs=[job], route_study=SCHEMA, park_label=park, policy_arm=arm,
             close_adapter=a["close_adapter"], scope="Paired known-route integration; one preselected fruit, "
             "not evidence of independent orchard-tree generalization."))
        protocols.append(protocol)
    save(root / "roster.json", dict(schema=truth.SCHEMA, cases=list(map(str, protocols)),
                                   inputs=shared | fingerprints(protocols), arms=list(ARMS), parks=list(PARKS)))
    print(json.dumps(dict(count=len(protocols), order=[p.parent.name for p in protocols])), flush=True)


def model_for(p, phase):
    return "close_adapter" if p["policy_arm"] == "phase_learned" and phase == "at_stem" else "adapter"


def features(key, images, state):
    if key == "adapter":
        return edge.gate(images, state)
    columns, border = edge.border_support(images[1, 0])
    values = state[edge.SUMMARY].tolist()
    return state, dict(columns=columns, edge_only=border, summary_before=values, summary_after=values)


@contextmanager
def install(p):
    from . import mobile_trial
    from task_vla_wire import RESEARCH_SCHEMA
    import task_vla_rollout as task

    original = task.WholePick.request_action
    encode = task.encode_feedback
    bank = {}

    def request(self, step, images, state, suffix=""):
        if self.recording:
            raise RuntimeError("A live comparison cannot use teacher actions")
        phase = self.phase
        key = model_for(p, phase)
        arm, old = self.arm, self.arm.policy
        active = old if key == "adapter" else bank["close"]
        checksum = active.metadata["adapter_sha256"]
        if checksum != p["inputs"][p[key]] or active.metadata["min_margin"] != .12:
            raise RuntimeError("The live VLA worker changed identity or minimum action margin")

        def observed(raw, x, feedback, schema, **controls):
            xx, k = encode(raw, x, feedback, schema, **controls)
            if schema != RESEARCH_SCHEMA:
                raise RuntimeError("The observed VLA state schema changed")
            k, proof = features(key, xx, k)
            with (self.directory / "routed_mobile_inputs.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(proof | dict(step=step, phase=phase, suffix=suffix, adapter=checksum,
                                                  encoded_sha256=edge.digest(xx, k))) + "\n")
            return xx, k

        arm.policy = active
        try:
            with patch.object(task, "encode_feedback", observed):
                action, evidence = original(self, step, images, state, suffix)
            return action, evidence | dict(active_adapter_sha256=checksum, active_adapter_role=key)
        finally:
            arm.policy = old

    with ExitStack() as stack:
        if p["policy_arm"] == "phase_learned":
            stack.enter_context(patch.object(mobile_trial, "connect_vla", routed.connect_two(
                mobile_trial.connect_vla, Path(p["close_adapter"]), bank)))
        stack.enter_context(patch.object(task.WholePick, "request_action", request))
        yield


def run(root, ident):
    p = read(root / "protocol.json")
    j, = p["jobs"]
    if ((os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("96", "1") or
            p["route_study"] != SCHEMA or p["cylinder_schema"] != cylinder.SCHEMA or
            j["id"] != ident or j["role"] != SELECTOR[p["policy_arm"]]):
        raise RuntimeError("Run only the frozen phase comparison in the isolated software simulator")
    require_hashes(p["inputs"] | j["inputs"])
    with install(p), truth.install(), cylinder.install():
        reserve.run(root, ident)


def check_input(p, event, folder, journal):
    phase = event["guard_state"]
    key = model_for(p, phase)
    expected = p["inputs"][p[key]]
    if event["active_adapter_sha256"] != expected or event["active_adapter_role"] != key:
        raise ValueError("An executed step did not use the registered phase worker")
    path = (folder / event["model_input"]).resolve()
    if not path.is_relative_to(folder / "whole_task"):
        raise ValueError("Policy input must be from this freshly measured episode")
    with np.load(path, allow_pickle=False) as inp:
        coded = edge.digest(inp["views"], inp["state"])
        values = inp["state"][edge.SUMMARY].tolist()
        columns, border = edge.border_support(inp["views"][1, 0])
    matches = [r for r in journal if r["encoded_sha256"] == coded and r["adapter"] == expected and
               r["phase"] == phase and r["step"] == event["step"]]
    if not matches or any(not matching_encoder(key, r, columns, border, values) for r in matches):
        raise ValueError("Cannot reproduce phase input routing from the actual observation bytes")
    return path, dict(phase=phase, action=event["action"], accepted=event["accepted"], margin=event["margin"],
                      adapter=key, edge_only=border, summary=values)


def matching_encoder(key, row, columns, border, values):
    before = row["summary_before"]
    after = [0., 0.] if key == "adapter" and border and before[1] > 0. else before
    return row["columns"] == columns and row["edge_only"] == border and row["summary_after"] == after == values


def custody(row, events, phases, folder):
    m = row["mobile"]
    binding, cargo, egress = (m[k] for k in ("binding", "cargo", "egress"))
    accepted = [q["action"] for q in phases if q["accepted"]]
    relevant = [q for q in accepted if q in REQUIRED_ACTIONS]
    close = next(q for q in phases if q["action"] == "CLOSE" and q["accepted"])
    finished = unique(events, "task_action_executed", action="FINISH")
    if (tuple(relevant) != REQUIRED_ACTIONS or close["margin"] < .12 or not finished or
            not all(m["bilateral"]) or not cargo["inside"] or cargo["model"] != binding["model"] or
            binding["site"] != row["job"]["site"] or finished["sim_time"] >= cargo["sim_time"] or
            not (math.isfinite(egress["travel_m"]) and egress["travel_m"] > 0.) or
            not (folder / "whole_task/cylinder_center.jsonl").is_file()):
        raise ValueError("Full task needs the native accepted close, same-fruit contact and post-drive custody")
    return dict(loaded_travel_m=egress["travel_m"], cargo=cargo["model"], cargo_position=cargo["center_in_tray_frame"],
                bilateral=m["bilateral"], site=binding["site"])


def audit(root):
    signed = fingerprints([Path(__file__), root / "roster.json"])
    rows = []
    for case in truth.cases(root):
        protocol = case / "protocol.json"
        p = read(protocol)
        j, = p["jobs"]
        folder = out_path(j)
        receipt, log = folder.with_suffix(".exit.json"), folder.with_suffix(".log")
        signed |= p["inputs"] | j["inputs"] | fingerprints([protocol, receipt, log])
        result = dict(park=p["park_label"], arm=p["policy_arm"], run=str(folder), process_exit=read(receipt)["code"])
        if not (folder / "scene/terrain_spawn.json").is_file():
            rows.append(result | dict(full=False, status="before_verified_world", error="No terrain startup receipt"))
            continue
        out = case / "audited"
        terrain.audit(case, out)
        verified = out / "verified.json"
        data = read(verified)
        signed |= data["inputs"] | fingerprints([verified, out / "spawn_verified.json"])
        row, = data["rows"]
        events_path = folder / "harvest.json"
        phases = []
        events = read(events_path)["events"] if events_path.is_file() else []
        journal_path = folder / "whole_task/routed_mobile_inputs.jsonl"
        journal = [json.loads(x) for x in journal_path.read_text().splitlines()] if journal_path.is_file() else []
        if journal:
            signed |= fingerprints([journal_path])
        for event in events:
            if event["event"] == "task_policy_step":
                path, phase = check_input(p, event, folder, journal)
                signed |= fingerprints([path])
                phases.append(phase)
        choice = (row.get("handoff", {}).get("choice") or {}).get("label")
        result |= dict(full=row["full_task"], status=row["status"], error=row.get("error"), choice=choice,
                       phases=phases, stages=row.get("stages"))
        if row["full_task"]:
            result |= custody(row, events, phases, folder)
            signed |= fingerprints([folder / "whole_task/cylinder_center.jsonl"])
        rows.append(result)
    require_hashes(signed)
    save(root / "verified_mobile_transfer.json", dict(schema=SCHEMA, inputs=signed, rows=rows))
    print(json.dumps([{k: v for k, v in row.items() if k not in ("phases", "stages")} for row in rows]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "batch", "run", "audit"))
    for name in ("root", "previous", "phase"):
        parser.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=name == "root")
    parser.add_argument("--job")
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.previous, a.phase, a.root)
    elif a.command == "batch":
        with patch.object(guard, "__spec__", __spec__):
            for case in truth.cases(a.root):
                guard.batch(case)
    elif a.command == "run":
        run(a.root, a.job)
    else:
        audit(a.root)
