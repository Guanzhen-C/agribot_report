"""Acquire two independent side anchors when a shared view cannot supply one."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_physical_outcome_audit as evidence
from . import orchard_physical_outcome_cross as study
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .stem_match_plan import comparable, pose_gap
from .stem_transport_data import rgbd


REVISION = "independent-oblique-anchors-after-shared-optical-veto-v89"


def freeze(old, root):
    template = old / "roster.json"
    roster = read(template)
    jobs = [r for r in roster["cases"] if (r["tree"], r["fixture"]) == (137, "aimed_plus")]
    if len(jobs) != 2:
        raise ValueError("Require the matched diagnostic with both measured failed anchor assignments")
    signed = roster["inputs"] | fingerprints([template, Path(__file__), Path(evidence.__file__)])
    configs, shared = {}, []
    for r in jobs:
        case = old / r["id"]
        old_out = case / "trial"
        status, path = case / "exit.json", case / "protocol.json"
        trace = old_out / "harvest.json"
        data = read(trace)["events"]
        proof = unique(data, "outcome_forced_assignment", side=r["side"])
        assignment = read(status)
        if (assignment["job"] != r or not assignment["code"] or not proof or
                set(proof["legal_choices"]) != set(study.ROLES) or
                any(v["first_anchor_ready"] for v in proof["candidates"].values()) or
                unique(data, "outcome_side_dispatched") or unique(data, "native_anchor_ramp_issued")):
            raise ValueError("Do not condition this study on a completed grasp or use a forbidden motion")
        shared.append(rgbd(Path(proof["frame"])))
        signed |= assignment["inputs"] | fingerprints([status, path, trace])
        configs[r["id"]] = read(path)
    a, b = shared
    if not comparable(a["tcp"], a["base"], b["tcp"], b["base"]):
        raise ValueError("Previously measured common views disagree in physical pose")
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    locked = []
    for r in jobs[::-1]:
        path = root / r["id"] / "protocol.json"
        path.parent.mkdir()
        save(path, configs[r["id"]] | dict(side_anchor_revision=REVISION, inputs=signed))
        locked.append(path)
    save(root / "roster.json", dict(schema=study.SCHEMA, inputs=signed | fingerprints(locked), cases=jobs[::-1],
         revision=REVISION, scope="Post-diagnostic continuation. Same fixed branch and body. Two newly acquired side "
         "anchors replace reuse of the unrecognized first frame; all original native phase and ramp gates remain."))


def worker(case):
    config = read(case / "protocol.json")
    if config.get("side_anchor_revision") != REVISION or config["study_mode"] != "stationary":
        raise ValueError("Run only the reserved stationary diagnostic")
    original_intervention = study.intervention

    def alternative(original, cfg, fixture, out, optics, side):
        base = original_intervention(original, cfg, fixture, out, optics, side)
        route = original(cfg, side, out, optics)

        class IndependentPair(base):
            def advance(self):
                source = unique(self.arm.report["events"], "task_policy_step", guard_state="pregrasp",
                                action="ADVANCE", accepted=True, model=self.model)
                if not source or source["policy"] != "SmolVLA" or source["margin"] < .12:
                    raise RuntimeError("The alternate observation prefix still requires native ADVANCE")
                self.arm.event("side_anchor_assignment", fixture=fixture, side=side, model=self.model,
                               original_vla_input=source["model_input"], sim_horizon_ns=study.T_SIM_NS,
                               first_reference="existing_pregrasp_vote_not_a_contact_anchor")
                return route.advance(self)

        return IndependentPair

    with patch.object(study, "intervention", alternative):
        study.worker(case, case / "trial")


def side_frames(out, events, row, cfg):
    arm = unique(events, "side_anchor_assignment", side=row["side"], fixture=row["fixture"])
    final = unique(events, "native_anchor_route_measured", role=row["side"])
    paths = [out / f"anchor_{i}.npz" for i in range(3)]
    count = sum(p.is_file() for p in paths)
    optical = None
    phase = "before_independent_pair" if not arm else "independent_pair_not_completed"
    if final:
        if not arm or final["frames"] != list(map(str, paths)) or not 0 < final["elapsed_s"] <= 8.:
            raise ValueError("Terminal measurement must follow both independent new exposures within the original budget")
        a, b, c = [rgbd(p) for p in paths]
        if (a["stamp"] >= b["stamp"] or b["stamp"] >= c["stamp"] or
                pose_gap(a["tcp"], b["tcp"])[0] < study.MIN_PAIR_M - .001 or
                any(pose_gap(a["base"], f["base"])[0] > .004 for f in (b, c))):
            raise ValueError("The two genuinely distinct side anchors cannot come from different body poses")
        gates = [e for e in events if e["event"] == "native_anchor_gate"]
        if not gates or any(g["anchor_frames"] != final["frames"][:2] for g in gates):
            raise ValueError("Contact check must use this route's two independent camera frames")
        optical = all(g["passed"] for g in gates)
        phase = "native_close_not_issued" if optical else "terminal_optical_veto"
    if arm and (not (out / arm["original_vla_input"]).is_file() or arm["sim_horizon_ns"] != study.T_SIM_NS or
                arm["first_reference"] != "existing_pregrasp_vote_not_a_contact_anchor" or
                not unique(events, "fixed_world_collision_witness", profile=row["fixture"])):
        raise ValueError("The original pregrasp observation is not part of the terminal support")
    return dict(menu=None, intent_assigned=bool(arm), actual_side=bool(final), anchor_count=count,
                first=None, optical=optical, route=final, stage=phase)


def audit(root):
    path = root / "roster.json"
    p = read(path)
    if p["revision"] != REVISION:
        raise ValueError("Not a registered independent-anchors experiment")
    signed = p["inputs"] | fingerprints([path, Path(__file__)])
    rows = []
    with patch.object(evidence, "frames", side_frames):
        for r in p["cases"]:
            row, sig = evidence.episode(root / r["id"], r)
            signed |= sig
            rows.append(row)
    require_hashes(signed)
    save(root / "verified_side_anchors.json", dict(revision=REVISION, inputs=signed, rows=rows))
    print(json.dumps([{k: r.get(k) for k in ("id", "stage", "anchor_count", "optical", "bilateral", "tray", "error")}
                      for r in rows]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for key in ("root", "old"):
        p.add_argument("--" + key, type=lambda v: Path(v).resolve(), required=key == "root")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.old, a.root)
    elif a.command == "record":
        with patch.object(study, "__spec__", __spec__):
            study.record(a.root, 100)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
