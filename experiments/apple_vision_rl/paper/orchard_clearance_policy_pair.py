"""Compare learned and geometric scores on previously undriven, clearance-qualified trees."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
import sys

from . import orchard_schedule_topology_live as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_factorized_schedule import FACTORS, SCHEMA as FACTOR_SCHEMA, installed
from .orchard_native_direction_pair import WRIST_MODE


SCHEMA = "clearance-qualified-native-ranking-pairs-v1"
SEED = 2026112141
MODES = ("learned", "projected")
SCHEDULE = "combined"


@contextmanager
def one_layout(fold):
    old = native.LAYOUTS
    native.LAYOUTS = (fold,)
    try:
        yield
    finally:
        native.LAYOUTS = old


def enrollment(fold, report, design, reserve, seen):
    audited = {r["tree"]: r for r in report["records"]}
    previous = set(seen)
    result = []
    for tree in design["rows"]:
        n, site = tree["tree"], tree["site"]
        row = dict(layout=fold, tree=n, site=site, chosen=None, alternatives=[])
        result.append(row)
        if n in previous:
            row["status"] = "previous_mobile_exposure"
            continue
        if n not in audited:
            row["status"] = "full_arm_shortlist_pending"
            continue
        checked = audited[n]
        if checked["site"] != site or checked["methods"] != tree["selected"]:
            raise ValueError("Park evaluation does not belong to the unchanged target roster")
        for tag in checked["methods"]["camera"]:
            guard = reserve[tag]
            actual = report["parks"][tag]
            if (guard["layout"], guard["tree"], guard["site"], actual["tree"], actual["site"]) != (fold,n,site,n,site):
                raise ValueError("A park clearance or visual/arm result changed trees")
            threshold = math.ceil(guard["development_residual_example_mm"])
            margin = guard["both_legs_clear_mm"]
            row["alternatives"].append(dict(park=tag, camera_arm=actual["robust_joint"], reserve_mm=margin,
                above_calibrated_example=margin>=threshold, cutoff_mm=threshold))
        suitable = [r for r in row["alternatives"] if r["camera_arm"] and r["above_calibrated_example"]]
        row["chosen"] = (min(suitable,key=lambda r:(-r["reserve_mm"],digest(SEED,n,r["park"]))) if suitable else None)
        row["status"] = "enrolled" if suitable else ("route_reserve_veto" if any(
            r["camera_arm"] for r in row["alternatives"]) else "camera_arm_veto")
    return result


def compile_case(root, held, row, path, summary, files, center, optics, weights, order):
    fold,tree = row["layout"],row["tree"]
    tag = row["chosen"]["park"]
    case = root/f"tree_{tree:05d}"
    alias = case/"registry"/"heldout_evaluation"
    atelier = alias/fold/"evaluation"
    (atelier/"interim").mkdir(parents=True)
    (alias/"locked_targets.json").symlink_to(held/"locked_targets.json")
    reg = held/fold/"evaluation"/"nominations.json"
    (atelier/"nominations.json").symlink_to(reg)
    record, = [r for r in summary["records"] if r["tree"]==tree]
    request = atelier/"interim/verified.json"
    save(request, summary|dict(inputs=files|fingerprints([path,reg]),records=[record|dict(
         methods=record["methods"]|dict(camera=[tag]))]))
    with one_layout(fold):
        native.materialize(alias.parent,center,optics,weights,case/"template")
    prepared = case/"template"/fold/"protocol.json"
    design = read(prepared)
    require_hashes(design["inputs"])
    if (design["tree"],design["park_id"],design["site"])!=(tree,tag,row["site"]):
        raise ValueError("Native preparation changed the fixed comparison site")
    original, = [r for r in design["runs"] if r["role"]=="scheduled"]
    require_hashes(original["inputs"])
    source=Path(original["branch"])
    bank=source/f"tree_{tree:03d}"/"learned"
    p, t, q = source/"comparison.json",bank/"trial.json",bank/"cohort.json"
    conf, trial, cohort = map(read,(p,t,q))
    row_conf, = conf["rows"]
    baselined = files|conf["inputs"]|trial["inputs"]|fingerprints([prepared,p,t,q,request])
    jobs=[]
    for method in order:
        branch=case/method/"fresh_front"
        work=branch/f"tree_{tree:03d}"/method
        work.mkdir(parents=True)
        c=branch/"comparison.json"
        h,f=work/"cohort.json",work/"trial.json"
        save(h,cohort)
        save(c,conf|dict(ranking_schema=SCHEMA,ranking_method=method,selected_case=dict(tree=tree,method=method),
             rows=[row_conf|dict(order=[method])],inputs=baselined,factor_schema=FACTOR_SCHEMA,factor_role=SCHEDULE,
             factor_flags=list(FACTORS[SCHEDULE]),scope="Same held-out fruit, route, scheduler and geometry checks; "
             "compare learned ranking with deterministic projection on the same type of measured candidate bank."))
        save(f,trial|dict(inputs=baselined|fingerprints([c,h])))
        jobs.append(dict(tree=tree,layout=fold,site=row["site"],park=tag,method=method,branch=str(branch),
                         inputs=fingerprints([c,h,f])))
    return jobs


def freeze(study, central, open_v, reserve, previous, center, optics, weights, root):
    held=study/"heldout_evaluation"
    reserve_doc=read(reserve)
    prior=[read(p) for p in previous]
    used={v["tree"] for r in prior for v in r["rows"] if v.get("status") != "not_run"}
    margins={r["park"]:r for r in reserve_doc["rows"]}
    paths={"central_leader":central,"open_v":open_v}
    samples={fold:read(path) for fold,path in paths.items()}
    registries={fold:held/fold/"evaluation"/"nominations.json" for fold in paths}
    rosters={fold:read(p) for fold,p in registries.items()}
    locked=held/"locked_targets.json"
    files=fingerprints([Path(__file__),reserve,*previous,*paths.values(),*registries.values(),locked])
    for doc in [reserve_doc,read(locked),*prior,*samples.values(),*rosters.values()]:
        files |= doc["inputs"]
    require_hashes(files)
    root.mkdir(exist_ok=False,parents=True)
    rows=[r for fold in paths for r in enrollment(fold,samples[fold],rosters[fold],margins,used)]
    fixed=sorted([r for r in rows if r["status"]=="enrolled"],key=lambda r:digest(SEED,"trial-order",r["tree"]))
    jobs=[]
    for i,row in enumerate(fixed):
        fold=row["layout"]
        order=MODES[::(-1 if i%2 else 1)]
        jobs.extend(compile_case(root,held,row,paths[fold],samples[fold],files,center,optics,weights,order))
    save(root/"protocol.json",dict(schema=SCHEMA,seed=SEED,inputs=files,registration=rows,runs=jobs,
        scope="Retain all frozen pruning and motion outcomes. Open-V arm checks pending at enrollment are not failures."))
    print(json.dumps(dict(registered=Counter(r["status"] for r in rows),
                     trials=[{k:r[k] for k in ("tree","park","method")} for r in jobs])),flush=True)


def run(branch,out):
    from .orchard_wrist_reacquisition import run as trial

    c=read(branch/"comparison.json")
    require_hashes(c["inputs"])
    if c["ranking_schema"]!=SCHEMA or c["ranking_method"] not in MODES or c["factor_role"]!=SCHEDULE:
        raise ValueError("Require the preregistered score policy under the common complete-sequence scheduler")
    with installed(SCHEDULE):
        trial(branch,out)


def batch(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Wrong mobile comparison")
    for job in cfg["runs"]:
        require_hashes(job["inputs"])
        branch=Path(job["branch"])
        parent=branch/f"tree_{job['tree']:03d}"/job["method"]/"runs"
        parent.mkdir(exist_ok=True)
        out=parent/f"tree_{job['tree']:03d}_{WRIST_MODE}"
        exit_trace=out.with_suffix(".exit.json")
        if exit_trace.is_file():
            continue
        args=[sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(out)]
        print(json.dumps(dict(tree=job["tree"],method=job["method"],stage="start")),flush=True)
        with out.with_suffix(".log").open("x",buffering=1) as log:
            status=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
        save(exit_trace,dict(argv=args,tree=job["tree"],mode=WRIST_MODE,code=status))
        print(json.dumps(dict(tree=job["tree"],method=job["method"],exit=status)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for key in ("root","study","central","open-v","reserve","center","optics","weights","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    p.add_argument("--previous",nargs="+",type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.action=="freeze" and all((a.study,a.central,a.open_v,a.reserve,a.previous,a.center,a.optics,a.weights)):
        freeze(a.study,a.central,a.open_v,a.reserve,a.previous,a.center,a.optics,a.weights,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="run" and a.output:
        run(a.root,a.output)
    else:
        p.error("Supply fixed enrollment inputs or an isolated run destination")
