"""Test how the original native VLA responds to measurements from two allowed retreat branches."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA, VIEW_SHAPE
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_custody_fit import score
from .sealed_hash_session import sealed_hash_session


SCHEMA = "retreat-branch-native-input-sensitivity-v150"
FACTORS = ("wrist_rgb", "wrist_depth_and_summary", "overview", "current_kinematics", "custody_and_travel")
KINEMATICS = np.r_[0:20, 28]
CUSTODY = np.r_[20:26, 29]
SUMMARY = slice(26, 28)
TRAVEL = [25, 29]
BRANCHES = {(.05, .03), (.035, -.007)}


def cross(good, bad, bits):
    bases = [good, bad]
    v = np.stack([bases[b]["views"][j] for j, b in enumerate(bits[:3])])
    s = bad["state"].copy()
    s[SUMMARY] = bases[bits[1]]["state"][SUMMARY]
    s[KINEMATICS] = bases[bits[3]]["state"][KINEMATICS]
    s[CUSTODY] = bases[bits[4]]["state"][CUSTODY]
    return v, s


def native_input(row, audited):
    dest = Path(row["run"])
    log = dest / "harvest.json"
    report = read(log)
    h = report["events"]
    by_phase = {phase: (i, e) for i, e in enumerate(h) if e["event"] == "task_policy_step"
                and (phase := e["guard_state"]) in ("attached", "clear")}
    (i, before), (j, after) = (by_phase[p] for p in ("attached", "clear"))
    cut, = [(k, e) for k, e in enumerate(h) if e["event"] == "chain_preclose_verified"]
    step, = [(k, e) for k, e in enumerate(h) if e["event"] == "retreat_selected"]
    done, = [(k, e) for k, e in enumerate(h) if e["event"] == "task_action_executed" and e["action"] == "RETREAT"]
    branch = step[1]["horizontal_m"], step[1]["drop_m"]
    fruit = after["model"]
    if (not cut[0] < i < step[0] < done[0] < j or before["action"] != "RETREAT" or
            not (row["contact"] and cut[1]["labels"] == [1, 1, 1, 1]) or done[1]["guard_state_after"] != "clear" or
            {e["model"] for e in (before, cut[1], step[1], done[1])} != {fruit} or
            branch not in BRANCHES or cut[1]["details"]["selected_retreat_m"] != list(branch)):
        raise ValueError("Use an actually executed originally legal retreat with verified fruit custody")
    paths, measured = [], []
    for e in (before, after):
        recorded = dest / e["model_input"]
        raw = recorded.parent / "raw" / recorded.name
        paths.extend((recorded, raw))
        with np.load(raw, allow_pickle=False) as f:
            if int(f["depth_stamp_ns"]) != e["wrist_stamp_ns"] or int(f["overview_stamp_ns"]) != e["overview_stamp_ns"]:
                raise ValueError("Original raw frames do not correspond to the prediction")
            measured.append(dict(tcp=f["tcp_in_base"].tolist(), base=f["base_in_world"].tolist(),
                                 joints=f["joint_positions"].tolist()))
    with np.load(paths[-2], allow_pickle=False) as f:
        views, state, text = f["views"], f["state"], f["instruction"].item()
    if views.shape != VIEW_SHAPE or state.shape != (30,) or not np.isfinite(state).all():
        raise ValueError("The baseline must have the same native VLA schema")
    if (after["active_adapter_sha256"] != audited["adapter"] or after["action"] != audited["action"] or
            after["margin"] != audited["margin"] or str(paths[-2]) != audited["path"]):
        raise ValueError("Changed the previously audited whole-task decision")
    actual = [a["tcp"][:3] for a in measured]
    return dict(views=views, state=state, instruction=text, original=after, files=[log, *paths],
                motion=dict(branch=branch, after=measured[1], before=measured[0],
                            displacement_m=math.dist(*actual), delta_tcp_m=(np.asarray(actual[1])-actual[0]).tolist(),
                            active_travel=state[TRAVEL].tolist(), discarded_routes=cut[1]["details"]["retreat_attempts"]))


def compare(model, samples, fit):
    output = {}
    expected = Action.MOVE_TO_TRAY
    measure = lambda v, s: score(model, v, s, samples["learned_value"]["instruction"], expected)
    bad = samples["learned_value"]
    for role in ("short_only", "always_long", "geometry_uncertainty"):
        control = samples[role]
        if control["instruction"] != bad["instruction"]:
            raise ValueError("Require the same task instruction and same target")
        rows = []
        for bits in product((0, 1), repeat=len(FACTORS)):
            v, s = cross(control, bad, bits)
            item = measure(v, s)
            if bits in ((0,)*5, (1,)*5):
                orig = samples[role if bits[0] == 0 else "learned_value"]["original"]
                if not np.allclose(item["scores"], orig["scores"], atol=1e-5, rtol=0):
                    raise ValueError("The unmodified original native score was not reproduced")
            margin = item["scores"][expected]-max(e for i, e in enumerate(item["scores"]) if i != expected)
            rows.append(dict(factors=bits, signed_tray_margin=margin, **item))
        entries = {r["factors"]: r for r in rows}
        restored = {name: entries[tuple(0 if i == k else 1 for i in range(len(FACTORS)))]["signed_tray_margin"]
                    for k, name in enumerate(FACTORS)}
        s = bad["state"].copy()
        s[TRAVEL] = control["state"][TRAVEL]
        movement = measure(bad["views"], s)
        output[role] = dict(native_margin=[rows[0]["signed_tray_margin"], rows[-1]["signed_tray_margin"]],
                            only_travel=movement, restoring_one=restored, factorial=rows)
    for recorded in fit:
        item = measure(samples[recorded["role"]]["views"], samples[recorded["role"]]["state"])
        if max(abs(a-b) for a,b in zip(item["scores"], recorded["scores"], strict=True)) > 1e-5:
            raise ValueError("Native fixed-input checks disagree")
    return output


def main_case(native, diagnosis, fit, out, device):
    import torch
    from task_vla_policy import model_for

    proof, diag, prior = map(read, (native, diagnosis, fit / "plan.json"))
    prior_measurement = read(fit / "verified_same_input_comparison.json")
    complete = [r for r in diag["rows"] if r["source"] == str(native)]
    calls = {r["case"]: r["clear"] for r in complete}
    loaded = {r["id"].split("_", 2)[-1]: native_input(r, calls[r["id"]]) for r in proof["rows"]}
    if (proof["pending"] or set(loaded) != {"short_only", "always_long", "geometry_uncertainty", "learned_value"} or
            loaded["learned_value"]["motion"]["branch"] != (.035, -.007) or
            any(r["motion"]["branch"] != (.05,.03) for role, r in loaded.items() if role != "learned_value")):
        raise ValueError("Use the known short-versus-standard cold starts, not new generated inputs")
    orig = Path(prior["init"])
    signed = fingerprints([native, diagnosis, fit / "plan.json", fit / "verified_same_input_comparison.json",
                           orig, Path(__file__), *(f for r in loaded.values() for f in r["files"])])
    confirm = [r | dict(role=r["case"].split("_", 2)[-1]) for r in prior_measurement["earlier_native_replay"]["frozen"]
               if r["case"] in calls]
    if any(c["adapter"] != signed[str(orig)] for c in calls.values()):
        raise ValueError("Use the same trained native adapter")
    require_hashes(diag["inputs"] | signed)
    torch.set_num_threads(2)
    model = model_for(device, RESEARCH_SCHEMA)
    model.restore(orig)
    with torch.no_grad():
        details = compare(model, loaded, confirm)
    motions = {k: v["motion"] for k, v in loaded.items()}
    if out.exists():
        raise FileExistsError(out)
    save(out, dict(schema=SCHEMA, inputs=signed, measured_motion=motions, comparisons=details,
                   scope="Model sensitivity on mixed copies of native inputs from the same known mobile park. "
                         "Recombinations are not necessarily physically realizable and never command motion. "
                         "Not an external test of the action policy or causal proof about the mechanical plant."))
    print(json.dumps(dict(motion={k: r["displacement_m"] for k, r in motions.items()},
                          comparisons={k: v["restoring_one"] for k, v in details.items()},
                          only_travel={k: [v["only_travel"]["action"],v["only_travel"]["margin"]]
                                       for k, v in details.items()})), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "diagnosis", "fit", "output"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    with sealed_hash_session():
        main_case(a.native, a.diagnosis, a.fit, a.output, a.device)
