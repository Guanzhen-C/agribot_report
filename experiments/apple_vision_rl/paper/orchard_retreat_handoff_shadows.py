"""Replay both registered inputs after the actual closed-loop trial, never on the live robot."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA, VIEW_SHAPE
from vla_wire import connect_vla
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_native_retreat_handoff import SCHEMA, verify_case
from .sealed_hash_session import sealed_hash_session


def annotate(reply):
    vector = np.asarray(reply["scores"])
    desired = int(Action.MOVE_TO_TRAY)
    if vector.shape != (len(Action),) or not np.isfinite(vector).all():
        raise ValueError("The original checkpoint must score every action")
    top = Action(reply["action"])
    rank = np.argsort(vector)
    if top != rank[-1] or not np.isclose(vector[rank[-1]]-vector[rank[-2]], reply["margin"], atol=1e-7):
        raise ValueError("Invalid original action scores or confidence")
    margin = float(vector[desired]-np.max(np.delete(vector, desired)))
    return dict(action=top.name, tray_margin=margin, tray_legal=margin >= .12, scores=reply["scores"])


def run(root, out):
    path = root / "verified_retreat_handoffs.json"
    report = read(path)
    lock = read(root / "roster.json")
    if report["schema"] != SCHEMA or len(report["rows"]) != len(lock["cases"]) or out.exists():
        raise ValueError("Wait for the terminal registered trials and use a new evidence file")
    p = verify_case(root / lock["cases"][0]["id"], lock)
    adapter = Path(read(Path(p["stationary"]))["adapter"])
    signed = report["inputs"] | fingerprints([path, adapter, Path(__file__)])
    require_hashes(signed)
    rows = []
    with connect_vla(adapter, out.with_suffix(".log"), whole_task=True) as worker:
        if (worker.metadata["adapter_sha256"] != p["adapter_sha256"] or worker.metadata["view_schema"] != RESEARCH_SCHEMA or
                worker.metadata["min_margin"] != .12):
            raise ValueError("Use the original inference contract, weight and confidence threshold")
        for row in report["rows"]:
            at = row["clear"]
            result = dict(id=row["id"], role=row["role"], actual_retained=row["retained"], raw=None, normalized=None)
            if at:
                with np.load(at["frame"], allow_pickle=False) as packet:
                    if packet["views"].shape != VIEW_SHAPE or not np.isfinite(packet["raw"]).all():
                        raise ValueError("The saved model inputs do not match the original contract")
                    payload = dict(views=base64.b64encode(packet["views"].tobytes()).decode("ascii"),
                                   instruction=packet["instruction"].item())
                    for tag in ("raw", "normalized"):
                        result[tag] = annotate(worker.request(payload | dict(state=packet[tag].tolist())))
                name = "normalized" if at["transformed"] else "raw"
                if (at["action"] != result[name]["action"] or not np.allclose(at["scores"], result[name]["scores"],
                        atol=1e-5, rtol=0.)):
                    raise ValueError("The actual closed-loop model vote is not exactly reproduced")
                result["measured_margin_gain"] = result["normalized"]["tray_margin"]-result["raw"]["tray_margin"]
            rows.append(result)
    save(out, dict(schema=SCHEMA, inputs=signed, rows=rows, scope="Both votes are computed on the "
              "same actually observed task input; never grant motion or counterfactual custody from these votes."))
    print(json.dumps([dict(id=r["id"], actual=r["actual_retained"],
                     raw=r["raw"] and r["raw"]["tray_margin"], normalized=r["normalized"] and r["normalized"]["tray_margin"])
                     for r in rows]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=True)
    a = p.parse_args()
    with sealed_hash_session():
        run(a.root, a.output)
