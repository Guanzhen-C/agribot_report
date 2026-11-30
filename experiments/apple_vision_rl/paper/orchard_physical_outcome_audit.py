"""Verify the actual available actions, optics, target contact and final custody."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import orchard_physical_outcome_cross as study
from . import orchard_physical_outcome_reissue as reissue
from .approach_capture import fingerprints, require_hashes
from .heldout_results import measured_leg, native_pad_counts, unique
from .joint_stations import read, save
from .orchard_anchor_route_bank import routes
from .orchard_cylindrical_center import load_fit
from .orchard_mobile_scout_evidence import command_receipts
from .orchard_scout_policy import state_actions
from .stem_axis_mobile_result import chassis
from .stem_match_plan import comparable, pose_gap
from .stem_transport_data import rgbd


def frames(out, events, row, cfg):
    menu = unique(events, "outcome_menu")
    cue = unique(events, "outcome_forced_assignment")
    dispatch = unique(events, "outcome_side_dispatched")
    side = unique(events, "outcome_side_measurement")
    final = unique(events, "native_anchor_route_measured")
    result = dict(menu=menu, intent_assigned=bool(cue), dispatched=bool(dispatch), actual_side=bool(side),
                  route=final, side_frame=None, first=None, optical=None)
    stage = "before_view_menu"
    if menu:
        choices = set(menu["admitted"])
        if (choices | set(menu["rejected"]) != set(study.ROLES) or choices & set(menu["rejected"])):
            raise ValueError("The live menu must account for both planned alternatives")
        stage = "assigned_action_unavailable" if row["side"] not in choices else "before_measured_shared_frame"
    if cue:
        if (not menu or row["side"] != cue["side"] or row["side"] not in menu["admitted"] or
                cue["legal_choices"] != menu["admitted"] or cue["start_ns"] != menu["start_ns"] or
                Path(cue["frame"]) != out / "anchor_0.npz"):
            raise ValueError("The same previously admitted observation must be assigned without knowing the outcome")
        optical = load_fit(Path(cfg["calibration"]))
        first = rgbd(Path(cue["frame"]))
        if (not comparable(first["tcp"], first["base"], menu["common_scout"], menu["base"]) or
                not menu["start_ns"] < first["stamp"] <= cue["first_stamp_ns"]):
            raise ValueError("The actual first exposure does not match its checked pose and clock")
        reserve = {key: c["forecast_s"] for key, c in cue["candidates"].items()}
        aims = {key: routes(menu["origin"], menu["terminal"])[key][0] for key in menu["admitted"]}
        recalculated = state_actions(cue["frame"], menu["terminal"], menu["base"], aims, reserve, optical)
        if recalculated != cue["candidates"]:
            raise ValueError("The causal view features differed from the raw starting observation")
        result["first"] = {k: first[k] for k in ("path", "tcp", "base", "stamp")} | dict(features=recalculated)
        stage = "shared_anchor_unavailable" if not recalculated[row["side"]]["first_anchor_ready"] else "before_side_motion"
    if dispatch:
        if not cue or dispatch["side"] != row["side"] or not recalculated[row["side"]]["first_anchor_ready"]:
            raise ValueError("A side trajectory ran without prior current evidence and eligibility")
        stage = "side_motion_without_measured_endpoint"
    if side:
        if not dispatch or side["side"] != row["side"] or Path(side["frame"]) != out / "anchor_1.npz":
            raise ValueError("Only a measured execution supplies a side outcome")
        middle = rgbd(Path(side["frame"]))
        if (not comparable(middle["tcp"], middle["base"], dispatch["target"], menu["base"]) or
                pose_gap(first["tcp"], middle["tcp"])[0] < study.MIN_PAIR_M - .001 or
                not first["stamp"] < middle["stamp"] <= menu["start_ns"] + study.T_SIM_NS):
            raise ValueError("Measured side exposure differs from the legal path or shared horizon")
        result["side_frame"] = {k: middle[k] for k in ("path", "tcp", "base", "stamp")} | dict(axis=side["axis"])
        if not side["axis"]:
            result["optical"] = False
        stage = "terminal_not_measured" if side["axis"] else "observed_side_without_axis"
    if final:
        if (not side or not side["axis"] or final["chosen_side"] != row["side"] or
                final["role"] != row["fixture"] or not 0. < final["elapsed_s"] <= 8. or
                final["frames"] != [str(out / f"anchor_{i}.npz") for i in range(3)]):
            raise ValueError("Final closed-loop optics require this physical assignment's own exposures")
        end = rgbd(Path(final["frames"][-1]))
        if (not comparable(end["tcp"], end["base"], menu["terminal"], menu["base"]) or
                not middle["stamp"] < end["stamp"] <= menu["start_ns"] + study.T_SIM_NS):
            raise ValueError("Terminal exposure drifted from its intended tool and body pose")
        stage = "terminal_optical_check"
    gates = [e for e in events if e["event"] == "native_anchor_gate"]
    if gates:
        if not final or any(e["anchor_frames"] != final["frames"][:2] for e in gates):
            raise ValueError("The terminal check must not borrow knowledge from a different exposure")
        result["optical"] = bool(all(g["passed"] for g in gates))
        stage = "native_close_not_issued" if result["optical"] else "terminal_optical_veto"
    return result | dict(stage=stage)


def motion(out, mission, model, permitted):
    events = mission["events"]
    nav = mission["navigation"]
    displacements = {}
    for phase, key in (("mobile_to_pickup", "initial_observed_base"), ("mobile_with_cargo", "parked_observed_base")):
        displacements[phase] = measured_leg(events, phase, mission[key]) if mission.get(key) else None
    cargo = unique(events, "mobile_cargo_verified", model=model)
    stable = unique(events, "fixed_world_station_rechecked")
    if not cargo:
        return dict(**displacements, cargo=None, complete=False, rest=stable)
    truth = command_receipts(out / "nav_truth.jsonl", events)
    contacts = chassis(out / "base_contacts.jsonl", mission["manifest"]["mobile_research"]["contact_topics"], permitted)
    done = (mission["status"] == "mobile_cargo_succeeded" and mission["harvested"] == [model] and cargo["inside"] and
            stable and stable["evidence"]["passed"] and all(displacements.values()) and len(truth) == len(nav) == 2 and
            all(r["status"] == "succeeded" and r["path_map_clear"] for r in nav) and contacts["instrumented"] and
            not contacts["unexpected"])
    return dict(**displacements, cargo=cargo, complete=bool(done), rest=stable, contacts=contacts, drive_commands=truth)


def episode(case, row):
    lock, status, log = case / "protocol.json", case / "exit.json", case / "run.log"
    p, r = map(read, (lock, status))
    if r["job"] != row or p["fixture"] != row["fixture"] or p["forced_view"] != row["side"]:
        raise ValueError("An assigned action or fixture changed")
    signed = p["inputs"] | r["inputs"] | fingerprints([lock, status, log])
    out = case / "trial"
    native = out / "harvest.json"
    result = row | dict(run=str(out), exit=r["code"], optical=None, contact=None, tray=None, loaded=None,
                        full=False, first=None, actual_side=False)
    if not native.is_file():
        if not r["code"]:
            raise ValueError("Exit success cannot stand in for a measured harvest")
        return result | dict(stage="before_harvest_trace", error=log.read_text().splitlines()[-1]), signed
    cfg = read(Path(p["stationary"])) if row["mode"] == "mobile" else p
    manifest = read(out / "scene/rdk/mission.json")
    model, = manifest["pickup_stops"][0]["target_models"]
    if manifest["paper_target_site"] != row["site"] or any(manifest[k] for k in reissue.FIELDS):
        raise ValueError("Fruit identity or the simulation-only gate changed")
    raw = read(native)
    events = raw["events"]
    observed = frames(out, events, row, cfg)
    fixed = unique(events, "fixed_world_collision_witness", profile=row["fixture"])
    if fixed and (fixed["world_motion_commanded"] or any(max(pose_gap(fixed[k], cfg["physical_profiles"][row["fixture"]]["pose"])) > 1e-6
                for k in ("actual", "collision", "declared"))):
        raise ValueError("The visual branch and the collision object must remain fixed in the same world")
    if observed["menu"] and not fixed:
        raise ValueError("The comparison has no independent physical fixture receipt")
    bite = unique(events, "task_policy_step", model=model, action="CLOSE", guard_state="at_stem", accepted=True)
    ramp = unique(events, "native_anchor_ramp_issued")
    contacts = unique(events, "stem_contacts_confirmed", model=model)
    detach = unique(events, "stem_detached_from_tree", model=model)
    release = unique(events, "task_policy_step", model=model, action="RELEASE", accepted=True)
    deposit = unique(events, "fruit_deposited", model=model)
    stow = unique(events, "task_action_executed", model=model, action="STOW")
    finish = unique(events, "vla_task_completed", model=model, scripted_demonstration=False)
    failed = unique(events, "native_anchor_failed")
    pads = native_pad_counts(contacts, model) if contacts else [0, 0]
    if (ramp and (not bite or bite["policy"] != "SmolVLA" or bite["margin"] < .12 or
                  bite["active_adapter_sha256"] != cfg["inputs"][cfg["adapter"]] or
                  not observed["optical"] or not 0 < ramp["age_s"] <= 10.) or
            detach and not (ramp and all(pads)) or contacts and not ramp):
        raise ValueError("Physical closure or detach lacked native optical/contact permission")
    ordered = (bite, ramp, contacts, detach, release, deposit, stow, finish)
    task = all(ordered) and all(a["sim_time"] <= b["sim_time"] for a, b in zip(ordered, ordered[1:]))
    permitted = (model, int(release["sim_time"] * 1e9)) if task else None
    done = None
    mission = out / "mission.json"
    if row["mode"] == "mobile" and mission.is_file():
        m = read(mission)
        if m["physical_can"] or m["manifest"]["paper_target_site"] != row["site"]:
            raise ValueError("A physical-device or different-target mission cannot count")
        done = motion(out, m, model, permitted)
    error = failed["error"] if failed else log.read_text().splitlines()[-1] if r["code"] else None
    receipt = out / "completed.json"
    stationary_custody = receipt.is_file() and read(receipt)["inside"] and read(receipt)["model"] == model
    tray = bool(task and (stationary_custody or done and done["complete"]))
    full = bool(row["mode"] == "mobile" and task and done and done["complete"])
    if r["code"] == 0 and not tray:
        raise ValueError("Successful exit without ordered live custody")
    reached = observed["actual_side"]
    result |= observed | dict(model=model, error=error, native_ramp=bool(ramp), bilateral=pads,
             contact=True if all(pads) else None, tray=True if tray else False if reached else None,
             loaded=full if row["mode"] == "mobile" and reached else None, full=full, mobility=done)
    if tray or ramp:
        result["stage"] = "loaded_custody" if full else "stationary_custody" if tray else "physical_closure"
    return result, signed


def contrasts(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["tree"], r["fixture"])].append(r)
    comparisons = []
    for (tree, profile), pair in groups.items():
        a, b = sorted(pair, key=lambda r: study.ROLES.index(r["side"]))
        left, right = a["first"], b["first"]
        matched = bool(left and right and a["actual_side"] and b["actual_side"] and comparable(
                   left["tcp"], left["base"], right["tcp"], right["base"]) and
                   all(set(x["features"]) == set(study.ROLES) for x in (left, right)))
        outcomes = {k: [a[k], b[k]] for k in ("optical", "contact", "tray", "loaded")}
        comparisons.append(dict(tree=tree, fixture=profile, matched=matched, observations=outcomes,
                                labels={k: v if matched and None not in v else None for k, v in outcomes.items()}))
    return comparisons


def audit(root, corrected):
    path, redo = root / "roster.json", corrected / "roster.json"
    original, repaired = map(read, (path, redo))
    if (repaired["reissue"] != reissue.REVISION or repaired["original"] != str(path) or
            repaired["cases"] != [r for r in original["cases"] if r["mode"] == "mobile"]):
        raise ValueError("All four corrected mobile launches must stay in the original design")
    signed = original["inputs"] | repaired["inputs"] | fingerprints([Path(__file__), path, redo])
    rows = []
    for row in original["cases"]:
        case = (corrected if row["mode"] == "mobile" else root) / row["id"]
        r, files = episode(case, row)
        rows.append(r)
        signed |= files
    pairs = contrasts(rows)
    require_hashes(signed)
    counts = Counter(r["stage"] for r in rows)
    save(root / "verified_outcomes.json", dict(schema=study.SCHEMA, inputs=signed, rows=rows, pairs=pairs,
         counts=counts, scope="Acquisition only. Unexecuted paths and absent force evidence are not negatives."))
    print(json.dumps(dict(stages=counts, pairs=pairs, stops=[(r["id"], r["error"]) for r in rows])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "corrected"):
        p.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    a = p.parse_args()
    audit(a.root, a.corrected)
