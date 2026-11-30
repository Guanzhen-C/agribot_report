"""Combine disjoint frozen mobile cohorts without counting repeated fruit or replay as motion."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_clearance_policy_pair import MODES, SCHEMA, SCHEDULE


def merge(paths,output):
    inputs=fingerprints([Path(__file__)])
    rows=[]
    pairs=[]
    scheduled=set()
    for root in paths:
        lock=root/"protocol.json"
        verified=root/"audited/verified.json"
        p,d=read(lock),read(verified)
        require_hashes(p["inputs"]|d["inputs"])
        ids={q["tree"] for q in d["pairs"]}
        if p["schema"]!=SCHEMA or ids&scheduled or any(not q["both_measured"] for q in d["pairs"]):
            raise ValueError("Only disjoint, completed registered physical cohorts may be combined")
        expected={(q["tree"],q["method"],q["site"],q["park"]) for q in p["runs"]}
        actual={(q["tree"],q["method"],q["site"],q["park"]) for q in d["rows"]}
        if (expected!=actual or len(actual)!=len(d["rows"]) or len(expected)!=len(ids)*2):
            raise ValueError("A registered branch, site or scorer is missing")
        for q in p["runs"]:
            c=read(Path(q["branch"])/"comparison.json")
            if c["factor_role"]!=SCHEDULE or c["ranking_method"]!=q["method"]:
                raise ValueError("A compared trial changed the common physical sequence scheduler")
        scheduled |= ids
        inputs |= p["inputs"]|d["inputs"]|fingerprints([lock,verified])
        rows.extend(d["rows"])
        pairs.extend(d["pairs"])
    report={}
    for mode in MODES:
        traces=[r for r in rows if r["method"]==mode]
        report[mode]=dict(enrolled=len(traces),observed=len(traces),
                          outcomes=Counter(r["status"] for r in traces),
                          phases=Counter(k for r in traces for k,v in r["stages"].items() if v))
    discordance=Counter((int(q["completed"]["learned"]),int(q["completed"]["projected"])) for q in pairs)
    have=[q for q in rows if q["common_state_counterfactual"] is not None]
    distinct=[]
    for q in have:
        choices=[q["common_state_counterfactual"][m] for m in MODES]
        if all(choices):
            distinct.append(len({(v["index"],v["kind"]) for v in choices})>1)
    tree_layouts={r["tree"]:r["layout"] for r in rows}
    summary=dict(tree_families=Counter(tree_layouts.values()),
                 paired_success={f"learned_{a}_projection_{b}":n for (a,b),n in discordance.items()},
                 both_reached_scheduler=sum(x["both_reached_scheduler"] for x in pairs),
                 drawable_banks=len(have),jointly_admitted_banks=len(distinct),direction_disagreements=sum(distinct))
    save(output,dict(inputs=inputs,methods=report,pairs=pairs,rows=rows,summary=summary,scope="Independent tree pairs, "
        "retaining every issued attempt. Read-only combination; choices replayed on one observed bank are not runs."))
    print(json.dumps(dict(methods=report,summary=summary)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts",required=True,nargs="+",type=lambda s:Path(s).resolve())
    p.add_argument("--output",required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    merge(a.cohorts,a.output)
