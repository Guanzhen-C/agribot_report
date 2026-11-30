"""Run the frozen learned and projection policies on exactly matched new fruits."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_native_prospective import SCHEMA as ADMISSION, SEED


SCHEMA = "orchard-native-projected-vs-learned-v1"
METHODS = ("learned","projected")
PAIR_BUDGET = 3


def order(tree):
    return list(METHODS[::-1] if int(digest(SEED,"first_policy",tree),16)%2 else METHODS)


def compile(root, prompts, center, optics, weights, out):
    from . import mobile_harvest_trials as pipeline
    from .mobile_harvest_search import SCHEMA as ARM_SCHEMA

    paths = [root/name for name in ("registration.json","admission.json","mechanics.json")]+[prompts]
    reg, prereg, arms, cues = [read(p) for p in paths]
    require_hashes(reg["inputs"]|prereg["inputs"]|arms["inputs"]|cues["inputs"]|prereg["checkpoints"])
    if (prereg["schema"]!=ADMISSION or prereg["outcomes_observed"] or
            cues["inputs"].get(str(paths[2]))!=file_hash(paths[2])):
        raise ValueError("Expected the untouched geometry and mounted front camera admission")
    by_tree = {r["tree"]:r for r in arms["records"]}
    cases, geometry, plan, rows, bank = [],[],[],[],{}
    for cue in cues["rows"]:
        t = cue["tree"]
        if cue["status"]!="captured" or len(cases)>=PAIR_BUDGET:
            rows.append(cue|dict(final_status=cue["status"] if cue["status"]!="captured" else "outside_fixed_pair_budget"))
            continue
        selected = by_tree[t]["selected"]
        station = selected["station"]
        if cue["site"]!=station["site"] or cue["split"]!="test":
            raise ValueError("Sensor admission may not change a new target")
        from scipy.spatial.transform import Rotation

        pose = Rotation.from_quat(station["base"][3:])
        picks = [dict(index=x["index"],world_direction=pose.apply(x["approach_direction_in_base"]).tolist(),
                      nominal_planned_cost_s=x["approach_duration_s"]) for x in selected["actions"]]
        cases.append(dict(tree=t,group="first_mobile_screen",case=cue))
        geometry.append(dict(tree=t,site=cue["site"],proposals=[station]))
        bank[t] = picks
        plan.append(dict(tree=t,site=cue["site"],count=1,selected=0,checks=[dict(index=0,passed=True,
                         grasp=dict(passed=dict(world_direction=picks[0]["world_direction"])))]))
        rows.append(cue|dict(final_status="scheduled",condition=dict(light="native_daylight",ingress_delta_m=0.),
                             perturbed_start=station["ingress"]["selected"]["path"][0],order=order(t)))
    out.mkdir(exist_ok=False)
    shared = fingerprints([Path(__file__),*paths,center,optics,weights])|prereg["checkpoints"]
    comparison = out/"comparison.json"
    scope = ("Prospective locked new trees. Plain V33 RGB-D model versus deterministic RGB-D projection, "
             "same actions, deadline policy and isolated physical simulated route. No test-tree refitting.")
    save(comparison,dict(schema=SCHEMA,inputs=shared,rows=rows,bank=bank,checkpoints=prereg["checkpoints"],scope=scope))
    if not cases:
        print(json.dumps(dict(admitted=0,registered=len(rows))),flush=True)
        return
    roster, geo, screen = [out/f"{name}.json" for name in ("roster","geometry","screen")]
    shared |= fingerprints([comparison])
    save(roster,dict(schema=ARM_SCHEMA,inputs=shared,catalogue=reg["catalogue"],trials=cases))
    save(geo,dict(schema=ARM_SCHEMA,inputs=shared|fingerprints([roster]),records=geometry,
                  padding_m=reg["padding_m"],radius_m=reg["radius_m"]))
    save(screen,dict(schema=ARM_SCHEMA,inputs=shared|fingerprints([geo]),records=plan))
    maximum = pipeline.NATIVE_NEW_LIMIT
    try:
        pipeline.NATIVE_NEW_LIMIT = PAIR_BUDGET
        pipeline.compile_trials(out,center,optics,weights)
    finally:
        pipeline.NATIVE_NEW_LIMIT = maximum
    frozen = pipeline.checked(out)
    cases_by_tree = {r["tree"]:r for r in frozen["trials"]}
    for row in rows:
        if row["final_status"]!="scheduled":
            continue
        for method in row["order"]:
            where = out/f"tree_{row['tree']:03d}"/method
            where.mkdir(parents=True)
            cohort = where/"cohort.json"
            save(cohort,dict(inputs=shared,rows=[row|dict(status="scheduled")]))
            save(where/"trial.json",frozen|dict(inputs=frozen["inputs"]|shared|fingerprints([cohort]),
                 trials=[cases_by_tree[row["tree"]]|dict(order=[WRIST_MODE])]))
    print(json.dumps(dict(pairs=len(cases),scheduled_trees=list(cases_by_tree),registered=len(rows))),flush=True)


def projected(_network, actions, _width):
    return np.array([a["geometric_hint"] for a in actions])


def trial(root, tree, method, output):
    from . import orchard_native_direction_pair, orchard_rolling_settle, terminal_view_online, terminal_view_switch
    from .orchard_source_clock_park import SourceClockPark

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Prospective runs are software simulation only")
    manifest = read(root/"comparison.json")
    require_hashes(manifest["inputs"])
    if manifest["schema"]!=SCHEMA or method not in METHODS:
        raise ValueError("A registered policy is required")
    old_bridge = terminal_view_switch.bridge
    old_source = orchard_rolling_settle.RollingPark
    old_score = terminal_view_online.output_scores
    try:
        orchard_rolling_settle.RollingPark = SourceClockPark
        terminal_view_switch.bridge = lambda base,cfg:orchard_rolling_settle.attach(base,cfg,0.)
        if method=="projected":
            terminal_view_online.output_scores = projected
        orchard_native_direction_pair.run(root,tree,method,output)
    finally:
        terminal_view_online.output_scores = old_score
        terminal_view_switch.bridge = old_bridge
        orchard_rolling_settle.RollingPark = old_source


def batch(root, only):
    manifest = read(root/"comparison.json")
    require_hashes(manifest["inputs"])
    for row in manifest["rows"]:
        n = row["tree"]
        if row["final_status"]!="scheduled" or (only and n not in only):
            continue
        for method in row["order"]:
            where = root/f"tree_{n:03d}"/method/"runs"
            where.mkdir()
            out = where/f"tree_{n:03d}_{WRIST_MODE}"
            cmd = [sys.executable,"-m",__spec__.name,"trial","--root",str(root),"--tree",str(n),
                   "--method",method,"--output",str(out)]
            print(json.dumps(dict(tree=n,method=method,stage="start")),flush=True)
            with out.with_suffix(".log").open("x",buffering=1) as fp:
                code = subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
            save(out.with_suffix(".exit.json"),dict(argv=cmd,tree=n,mode=WRIST_MODE,code=code))
            print(json.dumps(dict(tree=n,method=method,exit=code)),flush=True)


def audit(root, output):
    from .live_mechanical_audit import audit_one
    from .mobile_harvest_trials import checked
    from .orchard_transfer_evidence import first_failure, material_check
    from .stem_transport_fit import get_terminal
    from .stem_view_result import audit as audit_motion
    from .terminal_view_online import load, output_scores

    conf = read(root/"comparison.json")
    require_hashes(conf["inputs"]|conf["checkpoints"])
    fits, width = load(conf["checkpoints"])
    inputs, result = fingerprints([Path(__file__),root/"comparison.json"]),[]
    for row in conf["rows"]:
        if row["final_status"]!="scheduled":
            continue
        n = row["tree"]
        for method in row["order"]:
            home = root/f"tree_{n:03d}"/method
            if not (home/"runs"/f"tree_{n:03d}_{WRIST_MODE}.exit.json").is_file():
                result.append(dict(tree=n,method=method,status="not_run"))
                continue
            case, = checked(home)["trials"]
            receipt = audit_one(home,n,WRIST_MODE,case["archive"],inputs)
            run = Path(receipt["directory"])
            material_check(run,row,receipt["process_exit"],inputs)
            guard = read(Path(case["guard"]))
            center = read(Path(guard["centering"]))
            fit = read(Path(center["fit"]))
            mobile = audit_motion(run,receipt["process_exit"],row["site"],get_terminal(Path(fit["late"])),inputs)
            h = read(run/"harvest.json")["events"] if (run/"harvest.json").is_file() else []
            found = unique(h,"online_terminal_forecast_choice")
            cert = unique(h,"mobile_station_certificate_recheck")
            if found:
                actions = [q for q in found["measurements"] if "learned_score" in q]
                scores = (np.mean([output_scores(net,actions,width) for net in fits],axis=0) if method=="learned"
                          else projected(None,actions,None))
                registered = conf["checkpoints"] if method=="learned" else {}
                if (len(actions)<2 or found["source_model"]!=registered or
                        not np.allclose(scores,[q["learned_score"] for q in actions],rtol=0.,atol=1e-7) or
                        found["choice"]!=max(zip(scores,actions,strict=True),key=lambda pair:(pair[0],-pair[1]["index"]))[1]["index"]):
                    raise ValueError("A live policy decision did not reproduce from its original observations")
                require_hashes(found["early_frames"])
                inputs |= found["early_frames"]
            if mobile["full_task"] and not found:
                raise ValueError("A completed run cannot skip the preregistered selection")
            result.append(dict(tree=n,method=method,status="tested",view=receipt,mobile=mobile,decision=found,
                               outcome=first_failure(mobile,receipt,cert)))
    save(output,dict(scope=conf["scope"],inputs=inputs,registration=conf["rows"],runs=result))
    print(json.dumps([{k:v for k,v in r.items() if k in ("tree","method","status","outcome")} for r in result]),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","trial","batch","audit"))
    for arg in ("root","prompts","center","optics","weights","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=arg=="root")
    p.add_argument("--tree",type=int)
    p.add_argument("--method",choices=METHODS)
    p.add_argument("--only",type=int,nargs="+")
    a = p.parse_args()
    if a.action=="freeze" and all((a.prompts,a.center,a.optics,a.weights,a.output)):
        compile(a.root,a.prompts,a.center,a.optics,a.weights,a.output)
    elif a.action=="trial" and a.tree is not None and a.method and a.output:
        trial(a.root,a.tree,a.method,a.output)
    elif a.action=="batch":
        batch(a.root,a.only)
    elif a.action=="audit" and a.output:
        audit(a.root,a.output)
    else:
        p.error("Supply input registration, policy, or output for the chosen action")


if __name__=="__main__":
    main()
