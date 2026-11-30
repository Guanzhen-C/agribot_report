"""Latch the actual stop packet before the next same-stamp observation replaces it."""

import argparse
import copy
from pathlib import Path
from unittest.mock import patch

from . import orchard_native_retreat_rest_window as window
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "exact-stop-body-sample-provenance-v152s"
NATIVE = window.earlier


def freeze(pilot, original, diagnostic, out):
    ref = window.verify(pilot)
    plan = read(pilot / "roster.json")
    case = pilot / plan["cases"][0]["id"]
    result = case / "exit.json"
    receipt = case / "trial/whole_task" / NATIVE.WITNESS
    old = read(result)
    a = read(receipt)
    q = a["query"]
    same = [r for r in q["body_packets"] if r["ns"] == q["body_ns"]]
    if (old["job"] != plan["cases"][0] or old["code"] == 0 or len(same) != 1 or q["base"] == same[0]["pose"] or
            a["certificate"] != {"accepted": False, "reason": "missing_continuous_base"}):
        raise ValueError("The reissue only repairs a known sample overwrite at the same coarse timestamp")
    measured = fingerprints([receipt, result, case / "trial/harvest.json"])
    if old["inputs"].get(str(receipt)) != measured[str(receipt)]:
        raise ValueError("The stopped observation and its recorded overwritten packet must be original")
    window.freeze(Path(ref["prior"]).parent, original, diagnostic, out)
    save(out / "latched_sample_reissue.json", dict(schema=SCHEMA, issue=str(case), inputs=measured |
         fingerprints([out / "rest_window_reissue.json", pilot / "rest_window_reissue.json", Path(__file__)]),
         scope="Copy the stopped packet window exactly when the original observation returns. No change to motion, "
               "time, contact, position, phase or confidence requirements; preserve both previous diagnostic roots."))


def verify(root):
    ref = read(root / "latched_sample_reissue.json")
    if ref["schema"] != SCHEMA:
        raise ValueError("Run the locked capture of the actual body sample")
    require_hashes(ref["inputs"])


def latch(original, observer_wrapper):
    def observe(self, step, suffix="", after=None):
        if self.phase != "clear":
            return observer_wrapper(original)(self, step, suffix, after=after)
        arm = self.arm
        captured = None
        wait = arm.wait_observation

        def take():
            nonlocal captured
            observed = wait()
            if captured is not None:
                raise RuntimeError("Expected one effective body acquisition for the actual clear-phase wrist frame")
            opened = getattr(arm, "_anchor_window", None)
            if opened is not None:
                captured = copy.deepcopy(opened)
            return observed

        def bind(actor, *args, **kwargs):
            with patch.object(arm, "wait_observation", take):
                result = original(actor, *args, **kwargs)
            arm._anchor_window = captured
            return result

        try:
            return observer_wrapper(bind)(self, step, suffix, after=after)
        finally:
            arm._anchor_window = None
    return observe


def worker(case):
    verify(case.parent)
    measured = NATIVE.tracked_observe
    with patch.object(NATIVE, "tracked_observe", lambda original: latch(original, measured)):
        window.worker(case)


def audit(root):
    verify(root)
    window.audit(root)
    plan = root / "verified_retreat_rest_window.json"
    final = root / "verified_retreat_handoffs.json"
    proof = read(final)
    signed = proof["inputs"] | fingerprints([plan, final, root / "latched_sample_reissue.json", Path(__file__)])
    require_hashes(signed)
    save(root / "verified_latched_custody.json", dict(schema=SCHEMA, inputs=signed, results=str(final)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "pilot", "original", "diagnostic"):
        p.add_argument("--"+k, type=lambda x: Path(x).resolve(), required=k=="root")
    p.add_argument("--limit", type=int, default=len(NATIVE.ORDER))
    a = p.parse_args()
    with sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.pilot, a.original, a.diagnostic, a.root)
        elif a.mode == "worker":
            NATIVE.obs.LIVE.reference.measured.isolated()
            worker(a.root)
        elif a.mode == "record":
            verify(a.root)
            with patch.object(NATIVE.obs.native.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
                NATIVE.obs.native.NATIVE.reference.tolerance.cross.record(a.root, a.limit)
        else:
            audit(a.root)
