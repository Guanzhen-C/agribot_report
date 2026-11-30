"""Start a dedicated settled-base observation window on the executed short branch."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_native_retreat_handoff as earlier
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "native-short-branch-independent-rest-window-v152r"


def freeze(prior, original, diagnostic, out):
    roster = read(prior / "roster.json")
    case = prior / roster["cases"][0]["id"]
    earlier.verify_case(case, roster)
    attempt = case / "exit.json"
    harvest = case / "trial/harvest.json"
    witness = case / "trial/whole_task" / earlier.WITNESS
    replay = read(attempt)
    before = read(witness)
    failure = unique(read(harvest)["events"], "task_policy_step", guard_state="clear")
    original_motion = fingerprints([harvest, witness])
    if (replay["job"] != roster["cases"][0] or replay["code"] == 0 or
            any(replay["inputs"].get(k) != v for k,v in original_motion.items()) or
            before["certificate"] != {"accepted": False, "reason": "missing_continuous_base"} or
            before["query"]["body_packets"] or not failure or failure["action"] != "RETREAT"):
        raise ValueError("Only remedy the first recorded missing-witness setup, not an unfavorable qualified result")
    earlier.freeze(original, diagnostic, out)
    save(out / "rest_window_reissue.json", dict(schema=SCHEMA, prior=str(case), inputs=original_motion |
         fingerprints([out / "roster.json", prior / "roster.json", attempt, Path(__file__)]),
         scope="Same previously registered four roles and full guards; add a new body packet window at the original "
               "checked retreat command, before the actual mechanical motion. Keep the original observed veto separately."))


def verify(root):
    p = read(root / "rest_window_reissue.json")
    if p["schema"] != SCHEMA:
        raise ValueError("Use the recorded rest-window setup reissue")
    require_hashes(p["inputs"])
    return p


def worker(case):
    verify(case.parent)
    base_track = earlier.tracked_retreat
    check = earlier.progress.still

    def tracked(original):
        def subscribe(self, model):
            arm = self.arm
            cartesian = arm.cartesian

            def bind(start, goal):
                path = cartesian(start, goal)
                if getattr(arm, "_anchor_window", None) is not None:
                    raise RuntimeError("Do not use body samples from the pre-close wrist snapshot")
                base = list(arm.observation["base_in_world"])
                pose = earlier.as_pose(goal)
                arm._anchor_window = check.Window(base, pose)
                check.record_packet(arm, arm._anchor_window)
                arm.event("native_retreat_rest_window_opened", model=model, base=base, goal=pose)
                return path

            with patch.object(arm, "cartesian", bind):
                return original(self, model)
        return base_track(subscribe)

    with patch.object(earlier, "tracked_retreat", tracked):
        earlier.worker(case)


def audit(root):
    verify(root)
    earlier.audit(root)
    result = root / "verified_retreat_handoffs.json"
    proof = read(result)
    signed = proof["inputs"] | fingerprints([result, root / "rest_window_reissue.json"])
    for row in proof["rows"]:
        if row["clear"]:
            fragment = root / row["id"] / "trial"
            events = read(fragment / "harvest.json")["events"]
            wake = unique(events, "native_retreat_rest_window_opened")
            w = read(fragment / "whole_task" / earlier.WITNESS)
            motion, query = w["motion"], w["query"]
            if (not wake or wake["model"] != motion["model"] or wake["goal"] != motion["goal"] or
                    round(wake["sim_time"]*1e9) > motion["dispatch_ns"] or not query["body_packets"]):
                raise ValueError("The certificate needs new measured feedback started before deployment of that path")
    require_hashes(signed)
    save(root / "verified_retreat_rest_window.json", dict(schema=SCHEMA, inputs=signed, evidence=str(result)))
    print(json.dumps(dict(registered=len(proof["rows"]), new_window=sum(r["clear"] is not None for r in proof["rows"]))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "prior", "original", "diagnostic"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=k=="root")
    p.add_argument("--limit", type=int, default=len(earlier.ORDER))
    a = p.parse_args()
    with sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.prior, a.original, a.diagnostic, a.root)
        elif a.mode == "worker":
            earlier.obs.LIVE.reference.measured.isolated()
            worker(a.root)
        elif a.mode == "record":
            verify(a.root)
            with patch.object(earlier.obs.native.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
                earlier.obs.native.NATIVE.reference.tolerance.cross.record(a.root, a.limit)
        else:
            audit(a.root)
