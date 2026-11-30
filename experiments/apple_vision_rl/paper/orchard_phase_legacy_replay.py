"""Compare the legacy legal-action mask against full-vocabulary approval on recorded views."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_phase_gate import VOTE_MARGIN, trigger
from .orchard_pregrasp_scores import SCORED


def legacy(row):
    from task_vla_wire import Action
    from .pregrasp_retry import PregraspRetry

    first = row["first"]
    if trigger(first["action"],first["margin"]) != "premature_close":
        return dict(retried=False,action=None,records=[])
    cursor = PregraspRetry(VOTE_MARGIN)
    for f in (first,*row["options"]["stay"]["votes"]):
        action = cursor.observe((f["wrist_ns"],f["overview_ns"]),f["tcp"][:3],
                                Action[f["action"]],f["scores"])
        if action is not None:
            return dict(retried=True,action=action.name,records=cursor.records)
    return dict(retried=True,action=None,records=cursor.records)


def replay(bank,output):
    doc = read(bank)
    if doc["schema"] != SCORED or doc["native_model"]["min_margin"] != VOTE_MARGIN:
        raise ValueError("Require the original score vectors and measured alternatives")
    inputs = doc["inputs"] | fingerprints([bank,Path(__file__),Path(__file__).with_name("pregrasp_retry.py")])
    require_hashes(inputs)
    cases, summary = [], {}
    for row in doc["rows"]:
        why = trigger(row["first"]["action"],row["first"]["margin"])
        if why is None:
            continue
        old = legacy(row)
        stay = row["options"]["stay"]["accepted_pair"]
        retreat = row["options"]["retreat"]["accepted_pair"]
        row_summary = dict(tree=row["tree"],fold=row["fold"],context=row["context"],initial=row["initial"],
                      reason=why,legacy=old,stay_native_advance=stay,retreat_native_advance=retreat)
        cases.append(row_summary)
        for label in (why,"all_eligible"):
            counts = summary.setdefault(label,Counter())
            counts.update(dict(cases=1,legacy_any=int(old["action"] is not None),
                               legacy_advance=int(old["action"]=="ADVANCE"),stay=int(stay),retreat=int(retreat)))
    save(output,dict(inputs=inputs,cases=cases,summary=summary,
                      scope="An exact legacy rule replay on static measured alternatives. It does not contain "
                            "subsequent motion or any physical effect of the legacy action. The published native "
                            "gate keeps the strict full-vocabulary margin, not the restricted legacy margin."))
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bank","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    replay(a.bank,a.output)
