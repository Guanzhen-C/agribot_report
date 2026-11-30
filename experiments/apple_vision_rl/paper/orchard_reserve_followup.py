"""Select an already certified same-fruit park using archived route reserve only."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path

from . import orchard_schedule_topology_live as live
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .orchard_factorized_schedule import FACTORS,SCHEMA
from .orchard_pre_exposure_schedule import METHOD


FOLD="central_leader"


@contextmanager
def only_central():
    previous=live.LAYOUTS
    live.LAYOUTS=(FOLD,)
    try:
        yield
    finally:
        live.LAYOUTS=previous


def freeze(source,reserve,study,center,optics,weights,root):
    prior=read(source)
    margin=read(reserve)
    rows=[q for q in prior["rows"] if q["case"]==FOLD]
    baseline,=[q for q in rows if q["role"]=="combined"]
    if (len(rows)!=len(FACTORS) or baseline["status"]!="startup_or_ingress" or
            not (baseline["error"] or "").startswith("Forward preview or stop envelope")):
        raise ValueError("This post-diagnostic probe follows a measured, retained ingress veto")
    old=study/"heldout_evaluation"
    original=old/FOLD/"evaluation"
    report=original/"verified.json"
    full=read(report)
    require_hashes(prior["inputs"]|margin["inputs"]|full["inputs"])
    registered,=[q for q in full["records"] if q["tree"]==baseline["tree"] and q["site"]==baseline["site"]]
    parks={q["park"]:q for q in margin["rows"] if q["tree"]==baseline["tree"] and q["site"]==baseline["site"]}
    first=parks[baseline["park"]]
    cutoff=math.ceil(first["development_residual_example_mm"])
    candidates=[t for t in registered["methods"]["camera"] if t!=first["park"] and full["parks"][t]["robust_joint"] and
                parks[t]["both_legs_clear_mm"]>=cutoff and parks[t]["both_legs_clear_mm"]>first["both_legs_clear_mm"]]
    if not candidates:
        raise ValueError("No already checked same-identity park has sufficient extra grid clearance")
    chosen=max(sorted(candidates),key=lambda t:parks[t]["both_legs_clear_mm"])
    locked=old/"locked_targets.json"
    scope="Post-veto same-fruit route diagnostic, not another held-out tree; frozen policy and contact thresholds."
    signed=prior["inputs"]|margin["inputs"]|full["inputs"]|fingerprints([source,reserve,report,locked,Path(__file__)])
    registry=root/"registry/heldout_evaluation"
    intake=registry/FOLD/"evaluation"
    (intake/"interim").mkdir(exist_ok=False,parents=True)
    (registry/"locked_targets.json").symlink_to(locked)
    (intake/"nominations.json").symlink_to(original/"nominations.json")
    verified=intake/"interim/verified.json"
    save(verified,full|dict(inputs=signed,scope=scope,records=[registered|dict(methods=registered["methods"]|dict(camera=[chosen]))]))
    with only_central():
        live.materialize(registry.parent,center,optics,weights,root/"template")
    template=root/"template"/FOLD/"protocol.json"
    reg=read(template)
    require_hashes(reg["inputs"])
    if (reg["tree"],reg["site"],reg["park_id"])!=(baseline["tree"],baseline["site"],chosen):
        raise ValueError("A different previously locked fruit was compiled")
    compiled,=[q for q in reg["runs"] if q["role"]=="scheduled"]
    require_hashes(compiled["inputs"])
    tree=reg["tree"]
    key=Path(f"tree_{tree:03d}")/METHOD
    b=Path(compiled["branch"])
    c,co,t=b/"comparison.json",b/key/"cohort.json",b/key/"trial.json"
    config,cohort,trial=map(read,(c,co,t))
    linked=signed|reg["inputs"]|config["inputs"]|trial["inputs"]|fingerprints([verified,template,c,co,t])
    jobs=[]
    for role in ("switch_top","combined"):
        dest=root/FOLD/role/"fresh_front"
        home=dest/key
        home.mkdir(parents=True)
        cc,rc,tc=dest/"comparison.json",home/"cohort.json",home/"trial.json"
        save(cc,config|dict(inputs=linked,factor_schema=SCHEMA,factor_role=role,factor_flags=list(FACTORS[role]),scope=scope))
        save(rc,cohort)
        save(tc,trial|dict(inputs=linked|fingerprints([cc,rc])))
        jobs.append(dict(case=FOLD,tree=tree,site=reg["site"],park=chosen,independent=False,
                         archive=reg["archive"],role=role,branch=str(dest),inputs=fingerprints([cc,tc])))
    save(root/"protocol.json",dict(schema=SCHEMA,scope=scope,runs=jobs,inputs=linked,
         first_park=first["park"],first_reserve_mm=first["both_legs_clear_mm"],reserve_mm=parks[chosen]["both_legs_clear_mm"],
         development_example_ceiling_mm=cutoff))
    print(json.dumps(dict(tree=tree,original=first["park"],alternate=chosen)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","reserve","study","center","optics","weights","root"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    freeze(a.source,a.reserve,a.study,a.center,a.optics,a.weights,a.root)
