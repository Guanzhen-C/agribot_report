"""Compare the frozen schedules on independently registered, actually driven parks."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints,require_hashes
from .catalog import file_hash
from .joint_routes import change
from .joint_stations import digest,read,save
from .orchard_pre_exposure_schedule import METHOD,ROLES,SCHEMA,batch


LAYOUTS=("central_leader","open_v")
LIVE="physical-cross-topology-schedule-pair-v1"


def materialize(study,center,optics,weights,root):
    from .orchard_measured_repair import SCHEMA as MEASURED
    from .orchard_native_prospective import SCHEMA as ADMISSION
    from .orchard_prospective_trials import compile as make_native
    from .orchard_terminal_live_trial import SCHEMA as HEAD
    from .orchard_wrist_reacquisition import SCHEMA as ACQUIRE

    root.mkdir(exist_ok=False,parents=True)
    locked=study/"heldout_evaluation/locked_targets.json"
    require_hashes(read(locked)["inputs"])
    inputs=fingerprints([locked,Path(__file__),center,optics,weights])
    for fold in LAYOUTS:
        source=study/"heldout_evaluation"/fold/"evaluation"
        assay=source/"interim/verified.json"
        reg=source/"nominations.json"
        report,design=read(assay),read(reg)
        require_hashes(report["inputs"]|design["inputs"])
        candidates=[tag for r in report["records"] for tag in r["methods"]["camera"] if report["parks"][tag]["robust_joint"]]
        if not candidates:
            raise ValueError(f"No jointly certified case for {fold}")
        tag=min(candidates,key=lambda s:(report["parks"][s]["tree"],s))
        record=report["parks"][tag]
        tree,site=record["tree"],record["site"]
        reg_row,=[r for r in design["rows"] if r["tree"]==tree]
        which=reg_row["parks"][tag]
        nominate={k:reg_row[k] for k in ("tree","site","split","stratum","previous_wrist_collection")}
        first=record["front_frames"][0]
        if first["status"]!="captured":
            raise ValueError("Archived target aim requires original measured front RGB-D")
        aim=nominate|{k:first[k] for k in ("front_path","front_sha256","base","pixel","cue")}|dict(status="captured")
        proof=Path(record["arm_proof"])
        checked=read(proof)
        bank=checked["whole_nominal"]["selected"]["actions"]
        actions=[bank[j]|dict(index=i) for i,j in enumerate(checked["common_direction_ids"])]
        if len(actions)<2:
            raise ValueError("A single direction cannot compare schedule selection")
        home=root/fold
        stages=home/"input"
        stages.mkdir(parents=True)
        cat=Path(design["catalogue"])
        cat_doc=read(cat)
        require_hashes(cat_doc["fingerprints"])
        navmap=Path(cat_doc["source"])/"rdk/map.yaml"
        closed=inputs|report["inputs"]|design["inputs"]|fingerprints([cat,navmap,assay,reg,proof,Path(aim["front_path"])])
        r,a,m,p=[stages/f"{n}.json" for n in ("registration","admission","mechanics","prompts")]
        save(r,design|dict(inputs=closed,targets=[nominate]))
        save(a,dict(schema=ADMISSION,inputs=closed,outcomes_observed=False,checkpoints=design["checkpoints"]))
        save(m,dict(records=[nominate|dict(selected=dict(station=which,actions=actions))],inputs=closed))
        save(p,dict(rows=[aim],inputs=closed|fingerprints([m])))
        compiled=home/"compiled"
        make_native(stages,p,center,optics,weights,compiled)
        info=read(compiled/"comparison.json")
        saved=compiled/f"tree_{tree:03d}"/METHOD
        t=read(saved/"trial.json")
        row,=t["trials"]
        guard_file=Path(row["guard"])
        guard=read(guard_file)
        centering_file=Path(guard["centering"])
        centering=read(centering_file)
        plan_file=Path(centering["plan"])
        plan=read(plan_file)
        require_hashes(info["inputs"]|t["inputs"]|guard["inputs"]|centering["inputs"]|plan["inputs"])
        sealed=closed|info["inputs"]|fingerprints([saved/"trial.json",saved/"cohort.json",guard_file,centering_file,plan_file])
        plans=home/"paths"
        plans.mkdir()
        routes={}
        for name,rec in plan["routes"].items():
            cli=list(rec["argv"])
            change(cli,"catalog",1,[str(cat)])
            change(cli,"full-map",1,[str(navmap)])
            if "--parked-only" in cli or "--record-contacts" not in cli:
                raise ValueError("This comparison must physically drive both legs and retain original contacts")
            routes[name]=rec|dict(argv=cli)
        lp,lc,lg=[plans/f"{n}.json" for n in ("plan","centering","guarded")]
        save(lp,plan|dict(routes=routes,inputs=plan["inputs"]|sealed))
        save(lc,centering|dict(plan=str(lp),inputs=centering["inputs"]|sealed|fingerprints([lp])))
        save(lg,guard|dict(centering=str(lc),inputs=guard["inputs"]|sealed|fingerprints([lp,lc])))
        case = row|dict(guard=str(lg),guard_sha256=file_hash(lg))
        scope="Same newly registered fruit, true driving, unchanged sensors and weights; only the scheduler can differ."
        jobs=[]
        order=list(ROLES)[::-1 if int(digest(2026112139,fold,tree),16)%2 else 1]
        for role in order:
            b=home/role/"fresh_front"
            trial=b/f"tree_{tree:03d}"/METHOD
            trial.mkdir(parents=True)
            c=b/"comparison.json"
            co=trial/"cohort.json"
            tpath=trial/"trial.json"
            br=sealed|fingerprints([lp,lc,lg])
            row_conf,=info["rows"]
            save(c,info|dict(inputs=br,rows=[row_conf|dict(order=[METHOD])],selected_case=dict(tree=tree,method=METHOD),
                 measured_repair=MEASURED,terminal_head_schema=HEAD,conditioned_report=design["terminal_head"],
                 reacquisition_schema=ACQUIRE,reacquisition_mode="fresh_front",
                 pre_exposure_schema=SCHEMA,schedule_role=role,live=LIVE,scope=scope))
            save(co,read(saved/"cohort.json"))
            save(tpath,t|dict(inputs=t["inputs"]|br|fingerprints([c,co]),trials=[case]))
            jobs.append(dict(round=0,role=role,branch=str(b),inputs=fingerprints([c,tpath])))
        save(home/"protocol.json",dict(schema=LIVE,layout=fold,tree=tree,site=site,park_id=tag,
             archive=aim,runs=jobs,inputs=sealed|fingerprints([lg]),scope=scope,
             note="Enrollment requires original front camera plus a common complete arm pair, not any rollout."))
        print(json.dumps(dict(layout=fold,tree=tree,park=tag,directions=len(actions),order=order)),flush=True)


def audit(root,output):
    from .orchard_prospective_trials import audit as native
    from .orchard_schedule_evidence import forecast_evidence,scheduled_evidence
    from .orchard_terminal_live_trial import audit as terminal

    output.mkdir(exist_ok=False,parents=True)
    rows=[]
    inputs=fingerprints([Path(__file__)])
    for fold in LAYOUTS:
        p=root/fold/"protocol.json"
        cfg=read(p)
        require_hashes(cfg["inputs"])
        inputs |= fingerprints([p])|cfg["inputs"]
        for job in cfg["runs"]:
            require_hashes(job["inputs"])
            branch=Path(job["branch"])
            nb=output/f"{fold}_{job['role']}_mobile.json"
            tb=output/f"{fold}_{job['role']}_terminal.json"
            native(branch,nb)
            doc=read(nb)
            inputs |= fingerprints([nb])|doc["inputs"]
            row,=doc["runs"]
            summary=dict(layout=fold,tree=cfg["tree"],site=cfg["site"],role=job["role"],raw=str(nb))
            if row["status"]=="not_run":
                rows.append(summary|dict(status="not_run"))
                continue
            here=Path(row["view"]["directory"])
            trace=here/"harvest.json"
            schedule,actual=None,None
            if trace.exists():
                h=read(trace)["events"]
                model=read(branch/"comparison.json")
                a,b=forecast_evidence(h,model,inputs)
                schedule,actual=scheduled_evidence(h,a,b)
                terminal(branch,nb,tb)
                inputs |= fingerprints([tb])|read(tb)["inputs"]
            full=row["mobile"]["full_task"]
            if full and (job["role"]=="scheduled" and not actual or job["role"]=="top_score" and schedule):
                raise ValueError("Physical result does not belong to its registered schedule")
            rows.append(summary|dict(status=row["outcome"],error=row["mobile"].get("error"),full_task=full,
                                     decision=actual,schedule=schedule))
    save(output/"verified.json",dict(rows=rows,inputs=inputs,scope="Independent full mobile cases, not stationary replay"))
    print(json.dumps([{k:r[k] for k in ("layout","tree","role","status")} for r in rows]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","audit"))
    for k in ("root","study","center","optics","weights","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--layout",choices=LAYOUTS)
    a=p.parse_args()
    if a.action=="freeze" and all((a.study,a.center,a.optics,a.weights)):
        materialize(a.study,a.center,a.optics,a.weights,a.root)
    elif a.action=="batch" and a.layout:
        batch(a.root/a.layout,0)
    elif a.action=="audit" and a.output:
        audit(a.root,a.output)
    else:
        p.error("Supply fixed study inputs, isolated layout or new audit directory")
