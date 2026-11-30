"""Independently replay the phase gate and audit the native physical endpoints."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_clearance_pair_evidence import native_summary, score_bank
from .orchard_factorized_evidence import joined, planning, stages, timing, verify_role
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_phase_gate import RESTORED_FRAME_S, VOTE_MARGIN, select, timely, timing_reserve, trigger
from .orchard_phase_native import SCHEMA, VARIANT
from .orchard_phase_probe import MAX_SIM_NS, MIN_SPACING_NS, RETRACTION_M, agree
from .orchard_phase_probe_evidence import vote
from .orchard_pregrasp_pairs import CHOICES, WAIT_RESERVE_S
from .orchard_schedule_evidence import scheduled_evidence
from .stem_match_plan import pose_gap


def canonical_ok(tcp, body, goal, reference):
    p, q = pose_gap(tcp, goal)
    x, y = pose_gap(body, reference)
    return p <= .0015 and q <= .012 and x <= .004 and y <= .015


def validate_retry(doc, config, signed, loaded):
    items = doc["events"]
    m = config["phase_role"]
    first = unique(items, "phase_gate_trigger")
    selection = unique(items, "phase_gate_choice")
    agreement = unique(items, "phase_gate_agreement")
    resumed = unique(items, "phase_gate_resumed")
    extra = [e for e in items if e["event"] == "phase_gate_vote"]
    move = [e for e in items if e["event"] == "phase_gate_motion"]
    if not first:
        if selection or agreement or resumed or extra or move:
            raise ValueError("An untriggered attempt moved under the retry")
        return None
    meta = doc["vla"]
    start = first["wrist_ns"]
    if (m == "native" or meta["min_margin"] != VOTE_MARGIN or
            trigger(first["action"], first["margin"]) != first["reason"] or len(extra) > 2):
        raise ValueError("Wrong phase, original margin or observation budget")
    for f in (first, *extra):
        raw = Path(f["raw"])
        with np.load(raw, allow_pickle=False) as im:
            tcp = f.get("tcp", im["tcp_in_base"].tolist())
            base = f.get("base", f.get("body"))
        vote(f | dict(files=fingerprints([raw, Path(f["encoded"])]), tcp=tcp, body=base), meta, items, signed)
        clock = f["clock"]
        if (not clock["accepted"] or clock["image_ns"] != f["wrist_ns"] or
                not timely(start, clock["after_ns"], clock["elapsed_wall_ns"])):
            raise ValueError("A retry vote was accepted outside its real exposure clock budget")
    for prior, current in zip((first, *extra), extra):
        if min(current[name]-prior[name] for name in ("wrist_ns", "overview_ns")) < MIN_SPACING_NS:
            raise ValueError("The second vote used unqualified or repeated exposure")
    if selection:
        menu = selection["choices"]
        if selection["role"] != m or selection["initial_ns"] != start or set(menu)-set(CHOICES) or "stay" not in menu:
            raise ValueError("The original policy or time envelope was changed")
        for k, plan in menu.items():
            reserve = plan["planned_s"]+config["phase_overhead"][k]+RESTORED_FRAME_S
            if (plan["motion_s"] < 0. or (plan["motion_s"] == 0.) != (k == "stay") or
                    plan["planned_s"] != WAIT_RESERVE_S+plan["motion_s"] or plan["reserve_s"] != reserve or
                    plan["admitted"] != timely(start, selection["now_ns"], selection["elapsed_wall_ns"], reserve)):
                raise ValueError("Recorded estimate differs from the registered age-limited mask")
        prob = selection["probabilities"]
        if m == "learned":
            out = loaded.predict(dict(first=first, initial=dict(path=first["raw"])))
            if not np.allclose([prob[a] for a in CHOICES],out,rtol=0.,atol=2e-7):
                raise ValueError("The signed model did not reproduce the selected view probabilities")
        elif prob:
            raise ValueError("A fixed observation policy consulted a learned score")
        if select(m, menu, prob) != selection["action"]:
            raise ValueError("View action does not follow the original legal menu and score")
    chosen = selection["action"] if selection else None
    wanted = np.asarray(first["origin"], dtype=float)
    if chosen == "retreat":
        wanted[:3] -= RETRACTION_M*np.asarray(first["axis"])
    if (extra and chosen not in CHOICES or len(move) > 2 or (move and chosen != "retreat") or
            (extra and chosen == "retreat" and not move)):
        raise ValueError("A view or motion was executed without a certified menu entry")
    for entry, step, point in zip(move, ("out","return"), (wanted,first["origin"])):
        if (entry["leg"] != step or not start <= entry["from_ns"] <= entry["to_ns"] <= start+MAX_SIM_NS or
                not canonical_ok(entry["actual"], first["body"], point, first["body"]) or
                pose_gap(entry["target"],point)[0] > 1e-7 or entry["position_error_m"] > .0015):
            raise ValueError("Retry trajectory did not reach the registered checked endpoint")
    if any(not canonical_ok(f["tcp"], f["base"], wanted, first["body"]) for f in extra):
        raise ValueError("One of the votes is not at the selected measured view")
    if agreement and (agreement["approved"] != agree(extra, VOTE_MARGIN) or
                      agreement["stamps_ns"] != [f["wrist_ns"] for f in extra]):
        raise ValueError("Recovery was not supported by two original unmodified decisions")
    policy_steps = [q for q in items if q["event"] == "task_policy_step" and q["step"] == first["step"]]
    if not resumed and policy_steps:
        raise ValueError("An unresolved phase inconsistency reached execution")
    if resumed:
        policy, = policy_steps
        raw = Path(resumed["raw"])
        signed |= fingerprints([raw])
        f, = [q for q in items if q["event"] == "native_optical_joint_sync" and q["frame"] == str(raw) and q["accepted"]]
        require_hashes({str(raw): f["sha256"]})
        with np.load(raw, allow_pickle=False) as im:
            stamp = int(im["depth_stamp_ns"])
            valid = canonical_ok(im["tcp_in_base"],im["base_in_world"],first["origin"],first["body"])
        if (not valid or not agreement or not agreement["approved"] or (chosen == "retreat" and len(move) != 2) or
                policy["action"] != "ADVANCE" or not policy["accepted"] or policy["guard_state"] != "pregrasp" or
                policy["wrist_stamp_ns"] != extra[-1]["wrist_ns"] or policy["model_input"] !=
                str(Path(extra[-1]["encoded"]).relative_to(raw.parents[2])) or
                resumed["original_ns"] != start or resumed["deadline_ns"] != start+MAX_SIM_NS or
                not extra[-1]["wrist_ns"] == resumed["source_stamp_ns"] < stamp == resumed["canonical_stamp_ns"] <=
                resumed["clock"]["after_ns"] <= resumed["granted_ns"] <= resumed["deadline_ns"] or
                not resumed["clock"]["accepted"]):
            raise ValueError("No subsequent canonical pose, exact native permission or original age proof")
    return dict(initial=first, choice=selection, votes=extra, motion=move, agreement=agreement, resumed=resumed)


def collect(root, out):
    import torch
    from .orchard_pregrasp_value import ViewValue
    from .orchard_terminal_live_trial import audit as terminal

    lock = root/"protocol.json"
    cfg = read(lock)
    if cfg["schema"] != SCHEMA or cfg["oversight_s"] != timing_reserve(read(Path(cfg["scores"]))):
        raise ValueError("Use only the frozen native study with development-only reserve")
    require_hashes(cfg["inputs"])
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False, parents=True)
    signed = cfg["inputs"] | fingerprints([lock, Path(__file__)])
    net = ViewValue(Path(cfg["fit"]), VARIANT)
    rows = []
    for j in cfg["runs"]:
        require_hashes(j["inputs"])
        branch = Path(j["branch"])
        config = read(branch/"comparison.json")
        if config["phase_role"] != j["role"] or config["phase_overhead"] != cfg["oversight_s"]:
            raise ValueError("The issued motion changed its registered role or buffer")
        label = f"{j['tree']}_{j['role']}"
        common = {k: j[k] for k in ("tree","role","site","park","independent","previous_reason")}
        tag = f"tree_{j['tree']:03d}"
        run = branch/tag/"learned"/"runs"/f"{tag}_{WRIST_MODE}"
        end, log = run.with_suffix(".exit.json"), run.with_suffix(".log")
        if not end.is_file():
            raise ValueError("A scheduled attempt has not ended")
        signed |= fingerprints([end,log]) | j["inputs"]
        if not run.is_dir() and read(end)["code"]:
            message = log.read_text().splitlines()
            rows.append(common | dict(status="bootstrap_failure",error=message[-1],stages={},retry=None))
            continue
        original = out/f"{label}_native.json"
        with native_summary() as audit:
            audit(branch,original)
        verified = read(original)
        signed |= verified["inputs"] | fingerprints([original])
        r, = verified["runs"]
        measured = Path(r["view"]["directory"])
        if run != measured:
            raise ValueError("Native path differs from the registered attempt")
        h = measured/"harvest.json"
        retry = schedule = performed = None
        clocks = []
        if h.is_file():
            witness = out/f"{label}_terminal.json"
            terminal(branch,original,witness)
            signed |= read(witness)["inputs"] | fingerprints([h,witness])
            doc = read(h)
            retry = validate_retry(doc,config,signed,net)
            e = doc["events"]
            first,bank,_ = score_bank(e,config,"learned",signed)
            with verify_role("combined"):
                schedule,performed = scheduled_evidence(e,first,bank)
            planning(e,schedule,"combined")
            clocks = joined(e,signed)
            timing(e,schedule,clocks)
            if (retry and schedule and not retry["resumed"]) or (performed and [c["image_ns"] for c in clocks
                    if c["accepted"]] != performed["anchor_stamps_ns"]):
                raise ValueError("Observation choice replaced the normal physical guards")
        if r["mobile"]["full_task"] and not performed:
            raise ValueError("The full task bypassed the certified scheduler")
        rows.append(common | dict(run=str(run),status=r["outcome"],error=r["mobile"].get("error"),
                    stages=stages(r,schedule,clocks),retry=retry,schedule=schedule,original=str(original)))
    counts = {}
    for r in rows:
        tag = r["role"]
        c = counts.setdefault(tag, Counter())
        c.update(dict(issued=1, trigger=int(r["retry"] is not None),
                      restored=int(bool(r["retry"] and r["retry"]["resumed"]))))
        c.update(k for k,v in r["stages"].items() if v)
    save(out/"verified.json",dict(inputs=signed,rows=rows,counts=counts,scope=cfg["scope"]))
    print(json.dumps(counts),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","output"):
        p.add_argument("--"+name, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    collect(a.root,a.output)
