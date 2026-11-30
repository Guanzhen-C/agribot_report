"""Isolate naturally changing wrist depth on freshly driven, equivalent open poses."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from task_vla_wire import ANNOTATED_INSTRUCTION, Action, RESEARCH_SCHEMA
from vla_wire import DEPTH_ROI, connect_vla
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_pregrasp_input_cross import BITS, FACTORS, cross
from .orchard_pregrasp_scores import extract, pack
from .orchard_sparse_depth_fit import MIN_MARGIN, near


def transition(row):
    votes = row["votes"]
    return [i for i,(a,b) in enumerate(zip(votes,votes[1:])) if row["label"] == "ADVANCE" and
            (a["action"],a["accepted"]) == ("ADVANCE",True) and (b["action"],b["accepted"]) != ("ADVANCE",True)]


def probe(policy, image, state):
    reply = policy.request(dict(views=base64.b64encode(image.tobytes()).decode("ascii"),state=state.tolist(),
                                instruction=ANNOTATED_INSTRUCTION))
    values = np.asarray(reply["scores"],np.float32)
    delta = float(values[int(Action.ADVANCE)]-np.max(np.delete(values,int(Action.ADVANCE))))
    return dict(signed_advance=delta, action=Action(reply["action"]).name, scores=values.tolist(),
                clears_original_margin=delta>=MIN_MARGIN)


def run(bank_file, scores_file, adapter, out):
    bank, scores = read(bank_file),read(scores_file)
    inputs = bank["inputs"]|scores["inputs"]|fingerprints([bank_file,scores_file,adapter,Path(__file__)])
    require_hashes(inputs)
    groups = {}
    for r in bank["rows"]:
        if r["complete"]:
            path = bank_file.parent/r["id"]/"trial/sparse_capture.json"
            if str(path) not in inputs:
                raise ValueError("Capture receipt not signed in the observation bank")
            groups[r["tree"]] = (r,read(path))
    answered = []
    out.mkdir(parents=True,exist_ok=False)
    with connect_vla(adapter,out/"native.log",whole_task=True) as policy:
        if (policy.metadata["view_schema"] != RESEARCH_SCHEMA or policy.metadata["min_margin"] != MIN_MARGIN or
                policy.metadata["adapter_sha256"] != inputs[str(adapter)]):
            raise ValueError("Use the original model and unmodified margin")
        for group in scores["rows"]["frozen"]:
            r, receipt = groups[group["tree"]]
            j = group["index"]
            collected = r["groups"][j]
            original = receipt["groups"][j]
            for i in transition(group):
                data = [extract(f,original["commanded"],receipt,inputs) for f in collected["raw"][i:i+2]]
                paths = [f["path"] for f in collected["raw"][i:i+2]]
                if paths != [f["path"] for f in group["votes"][i:i+2]]:
                    raise ValueError("Do not compare to a different exposure or offline row")
                packed = [dict(zip(("views","state"),pack(f,RESEARCH_SCHEMA),strict=True)) for f in data]
                rows = [probe(policy,*cross(packed,bits))|dict(bits=bits) for bits in BITS]
                for row,vote in zip((rows[0],rows[-1]),group["votes"][i:i+2],strict=True):
                    if not np.allclose(row["scores"],vote["scores"],atol=1e-5,rtol=0):
                        raise ValueError("The untouched scores of the two current captures did not reproduce")
                values = {r["bits"]:r["signed_advance"] for r in rows}
                restored = {k: values[tuple(int(m != n) for m in range(len(FACTORS)))] for n,k in enumerate(FACTORS)}
                a,b = [f["wrist_depth_m"][DEPTH_ROI] for f in data]
                cells = []
                for y,x in zip(*np.nonzero(near(a) != near(b))):
                    raw = data[1]["wrist_depth_m"].copy()
                    raw[DEPTH_ROI][y,x] = a[y,x]
                    v = probe(policy,*pack(data[1]|dict(wrist_depth_m=raw), RESEARCH_SCHEMA))
                    cells.append(dict(roi=[int(y),int(x)],before_m=float(a[y,x]),after_m=float(b[y,x]), **v))
                answered.append(dict(tree=group["tree"],case=r["id"],group=j,pair=i, raw=paths,
                        evidence=collected["measured_pairs"][i], margins=[rows[0]["signed_advance"],rows[-1]["signed_advance"]],
                        restored_one_factor=restored,occupancy_cell_restorations=cells,cross=rows))
    save(out/"contour_cross.json",dict(inputs=inputs, factors=FACTORS, rows=answered,
         scope="Conditional retrospective inference on matched pregrasp poses. Restored frames are diagnostic "
               "interventions, not camera observations used by a live policy or executed grasp labels."))
    print(json.dumps([dict(tree=r["tree"],evidence=r["evidence"],actual=r["margins"],
             restored=r["restored_one_factor"],cells=[q["signed_advance"] for q in r["occupancy_cell_restorations"]])
             for r in answered]),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bank","scores","adapter","output"):
        p.add_argument("--"+key,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    run(a.bank,a.scores,a.adapter,a.output)
