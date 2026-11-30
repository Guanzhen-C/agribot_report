"""Isolate the optical intervention after both guarded drives were censored."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_wrist_reacquisition import METHOD,MODES,SCHEMA, audit, batch


def parked_argv(argv):
    result=list(argv)
    for flag,count in (("--start",3),("--exit",3),("--verify-map-path",0),
                       ("--observed-egress",0),("--predictive-egress-stop",0)):
        i=result.index(flag)
        del result[i:i+1+count]
    return [*result,"--parked-only"]


def freeze(source,root):
    protocol,result=source/"protocol.json",source/"verified.json"
    cfg,prior=map(read,(protocol,result))
    require_hashes(cfg["inputs"]|prior["inputs"])
    if cfg["schema"]!=SCHEMA or set(r["variant"] for r in prior["rows"])!=set(MODES) or any(
            r["aim_used"] or r["verified_wrist"] or "stop envelope" not in (r["error"] or "") for r in prior["rows"]):
        raise ValueError("Only the two verified route vetoes justify the isolated stationary diagnostic")
    scope="Controlled stationary, no drive enabled and no new geometry. Not an end-to-end route or new-tree trial."
    tree=cfg["tree"]
    prefix=Path(f"tree_{tree:03d}")/METHOD
    inputs=cfg["inputs"]|prior["inputs"]|fingerprints([Path(__file__),protocol,result])
    root.mkdir(exist_ok=False)
    captures=[]
    for mode in MODES:
        old=source/mode
        here=root/mode
        run=here/prefix
        run.mkdir(parents=True)
        previous_trial=old/prefix/"trial.json"
        metas=read(previous_trial)
        task,=metas["trials"]
        g=Path(task["guard"])
        guard=read(g)
        c=Path(guard["centering"])
        centering=read(c)
        p=Path(centering["plan"])
        plan=read(p)
        require_hashes(metas["inputs"]|guard["inputs"]|centering["inputs"]|plan["inputs"])
        signed=inputs|fingerprints([old/"comparison.json",previous_trial,g,c,p])
        routes={k:r|dict(argv=parked_argv(r["argv"])) for k,r in plan["routes"].items()}
        cp,pp,cc,gg=(here/n for n in ("comparison.json","plan.json","centering.json","guarded.json"))
        co=run/"cohort.json"
        save(cp,read(old/"comparison.json")|dict(scope=scope,inputs=signed))
        save(pp,plan|dict(routes=routes,inputs=plan["inputs"]|signed,scope=scope))
        save(cc,centering|dict(plan=str(pp),inputs=centering["inputs"]|signed|fingerprints([pp])))
        save(gg,guard|dict(centering=str(cc),inputs=guard["inputs"]|signed|fingerprints([cc,pp])))
        save(co,read(old/prefix/"cohort.json"))
        trial=run/"trial.json"
        save(trial,metas|dict(inputs=metas["inputs"]|signed|fingerprints([cp,pp,cc,gg,co]),
             trials=[task|dict(guard=str(gg),guard_sha256=file_hash(gg))],scope=scope))
        captures.extend((cp,trial))
    save(root/"protocol.json",cfg|dict(inputs=inputs|fingerprints(captures),scope=scope))


def report(root):
    if not (root/"verified.json").exists():
        audit(root)
    x=root/"verified.json"
    proof=read(x)
    signed=proof["inputs"]|fingerprints([x,Path(__file__)])
    require_hashes(signed)
    rows=[]
    for r in proof["rows"]:
        folder=Path(r["directory"])
        m,h=folder/"mission.json",folder/"harvest.json"
        if not m.is_file() or not h.is_file():
            rows.append(r|dict(status="startup_incomplete"))
            continue
        mission,harvest=read(m),read(h)
        signed |= fingerprints([m,h])
        if mission["physical_can"] or mission.get("navigation") or r["full_task"]:
            raise ValueError("This file cannot be reported as a fixed-base optical diagnostic")
        bound=unique(harvest["events"],"paper_visual_target_bound")
        rows.append(r|dict(status=mission["status"],bound_site=bound["site"] if bound else None,
              iterations=sum(e["event"]=="native_checked_wrist_action" for e in harvest["events"]),
              deposit=unique(harvest["events"],"fruit_deposited") is not None))
    save(root/"verified_parked.json",dict(inputs=signed,rows=rows,scope="No driving and no end-to-end mission success claim."))
    print(json.dumps(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","batch","report"))
    p.add_argument("--source",type=lambda x:Path(x).resolve())
    p.add_argument("--root",type=lambda x:Path(x).resolve(),required=True)
    a=p.parse_args()
    if a.mode=="freeze" and a.source:
        freeze(a.source,a.root)
    elif a.mode=="batch":
        batch(a.root)
    elif a.mode=="report":
        report(a.root)
    else:
        p.error("Supply the signed two-route evidence")
