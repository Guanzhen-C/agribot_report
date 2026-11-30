"""Locate a phase decision flip between consecutive observations at one settled pregrasp."""

import argparse
import base64
from itertools import product
import json
from pathlib import Path

import numpy as np
from task_vla_wire import Action, RESEARCH_SCHEMA, VIEW_SHAPE
from vla_wire import connect_vla

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_match_plan import pose_gap


FACTORS = ("wrist_rgb", "wrist_depth", "depth_summary", "overview", "other_state")
BITS = tuple(product((0, 1), repeat=len(FACTORS)))


def cross(encoded, b):
    view = np.stack([encoded[b[i]]["views"][j] for i,j in ((0,0),(1,1),(3,2))])
    state = encoded[b[4]]["state"].copy()
    state[26:28] = encoded[b[2]]["state"][26:28]
    return view,state


def run(case, verified, out):
    log, protocol, status = case/"trial/harvest.json", case/"protocol.json", case/"exit.json"
    h, p, audit = map(read,(log,protocol,verified))
    row, = (r for r in audit["rows"] if r["id"] == p["case"]["id"])
    if row["error"] != "RuntimeError: Two unmodified ADVANCE votes were not supported at the measured pregrasp pose":
        raise ValueError("Use a measured VLA consensus failure, not a geometry or closing veto")
    votes = [v for v in h["events"] if v["event"] == "pregrasp_advance_consensus"][:2]
    a,b = votes
    if not a["usable"] or b["usable"] or a["min_margin"] != b["min_margin"] or a["min_margin"] != .12:
        raise ValueError("Require a valid forward vote followed by one without the same native permission")
    base, tool = [pose_gap(a[k],b[k]) for k in ("base","tcp")]
    if max(base[0],tool[0]) > .0001 or max(base[1],tool[1]) > .001 or a["joints"] is None:
        raise ValueError("These are not consecutive views of the same pregrasp pose")
    paths = [case/"trial"/v["model_input"] for v in votes]
    raw = [Path(v["raw_frame"]) for v in votes]
    cfg = read(Path(p["stationary"]))
    adapter = Path(cfg["adapter"])
    signed = audit["inputs"] | fingerprints([verified,log,protocol,status,adapter,Path(__file__),*paths,*raw])
    require_hashes(signed)
    encoded = []
    for path, receipt, vote in zip(paths,raw,votes,strict=True):
        with np.load(path,allow_pickle=False) as f, np.load(receipt,allow_pickle=False) as sensor:
            if ([int(sensor[k]) for k in ("depth_stamp_ns","overview_stamp_ns")] != vote["stamps"] or
                    f["state"].shape != (30,) or f["views"].shape != VIEW_SHAPE or f["views"].dtype != np.uint8):
                raise ValueError("A saved decision does not match its original sensor packet")
            encoded.append(dict(views=f["views"],state=f["state"],instruction=f["instruction"].item()))
    text = encoded[0]["instruction"]
    if text != encoded[1]["instruction"]:
        raise ValueError("Do not change either target or task wording")
    out.mkdir(parents=True,exist_ok=False)
    results = []
    with connect_vla(adapter,out/"vla.log",whole_task=True) as vla:
        if (vla.metadata["view_schema"] != RESEARCH_SCHEMA or vla.metadata["min_margin"] != .12 or
                vla.metadata["adapter_sha256"] != h["vla"]["adapter_sha256"]):
            raise ValueError("Use the same native policy and unchanged gate")
        for b in BITS:
            views,state = cross(encoded,b)
            reply = vla.request(dict(views=base64.b64encode(views.tobytes()).decode("ascii"),
                                     state=state.tolist(),instruction=text))
            score = reply["scores"]
            if len(set(b)) == 1 and not np.allclose(score,votes[b[0]]["scores"],atol=1e-5,rtol=0):
                raise ValueError("Exact original forward/blocked scores failed to reproduce")
            margin = score[int(Action.ADVANCE)]-max(s for i,s in enumerate(score) if i != int(Action.ADVANCE))
            results.append(dict(factors=b,action=Action(reply["action"]).name,signed_advance_margin=margin,
                                accepted_advance=margin>=.12,scores=score))
    values = {tuple(r["factors"]): r["signed_advance_margin"] for r in results}
    n = len(FACTORS)
    restored = {f: values[tuple(0 if i == j else 1 for i in range(n))] for j,f in enumerate(FACTORS)}
    report = dict(files=list(map(str,paths)),factors=FACTORS,pose_gap=dict(tool=tool,base=base),
          recorded=[values[(0,)*n],values[(1,)*n]],restoring_one=restored,rows=results,
          scope="Offline inference only: crossed values were never sent to Gazebo or used to train. "
                "A factor that changes the model decision is not a cause of a physical grasp outcome.",inputs=signed)
    save(out/"verified_input_cross.json",report)
    print(json.dumps(dict(recorded=report["recorded"],restoring_one=restored,pose_gap=report["pose_gap"])),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("case","verified","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    run(a.case,a.verified,a.output)
