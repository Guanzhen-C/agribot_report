"""Use the fixed V38 nomination rules on the V61 geometry-only cohort."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_confirmation_cohort import SCHEMA
from .orchard_geometry_benchmark import SCHEMA as GEOMETRY
from .orchard_topology_transfer import nominate


def prepare(registered,discovery,atlas,output):
    cohort = read(registered)
    if cohort["schema"]!=SCHEMA or any(r["status"]!="geometry_only_not_screened" for r in cohort["rows"]):
        raise ValueError("Only the outcome-unobserved geometry cohort may use blind admission")
    expected = {(j["layout"],j["tree"]):j["target"] for j in cohort["rows"]}
    paths = list(map(Path,cohort["layouts"]))
    signed = cohort["inputs"]|fingerprints([Path(__file__),registered,*paths])
    for p in paths:
        if read(p)["policy_outcomes_observed"]:
            raise ValueError("No previously observed policy outcome may inform the selection")
    require_hashes(signed)
    output.mkdir(exist_ok=False,parents=True)
    alias = output/"geometry_alias"
    alias.mkdir()
    save(alias/"locked.json",dict(schema=GEOMETRY,policy_outcomes_observed=False,
             inputs=signed,layouts=cohort["layouts"]))
    root = output/"nomination"
    nominate(discovery,alias,atlas,root)
    saved = []
    rows = []
    for p in paths:
        label = read(p)["layout"]
        book = root/label/"evaluation/nominations.json"
        roster = read(book)
        signed |= roster["inputs"]|fingerprints([book])
        saved.append(str(book))
        for x in roster["rows"]:
            if expected.pop((label,x["tree"]))!=x["site"]:
                raise ValueError("The unchanged nominator must select the same locked fruit")
            rows.append(dict(layout=label,tree=x["tree"],site=x["site"],parks=len(x["parks"]),
                             pending=[k for k in x["parks"]],status="route_proposed" if x["parks"] else "no_geometry_route"))
    if expected or len(rows)!=len(cohort["rows"]):
        raise ValueError("Failed or empty trees must remain in the registered denominator")
    require_hashes(signed)
    save(output/"admission_proposals.json",dict(inputs=signed,rows=rows,nominations=saved,
         scope="Frozen geometric route/park nomination only. No policy outcomes, no capture or arm certification."))
    print(json.dumps(dict(trees=len(rows),with_route=sum(bool(r["parks"]) for r in rows),
                          park_candidates=sum(r["parks"] for r in rows))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","discovery","atlas","output"):
        p.add_argument("--"+k,required=True,type=lambda x:Path(x).resolve())
    a = p.parse_args()
    prepare(a.cohort,a.discovery,a.atlas,a.output)
