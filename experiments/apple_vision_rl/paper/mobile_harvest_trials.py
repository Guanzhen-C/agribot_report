"""Use the same feasible mobile route with learned versus shortest wrist decisions."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import live_mechanical_wrist as live
from . import mechanical_view_value as value
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_routes import change
from .joint_stations import digest, read, save
from .mobile_harvest_search import SCHEMA as SEARCH
from .wrist_view_q import SEEDS


SCHEMA = "robust-mobile-approach-native-wrist-policy-transfer-v1"
MODES = ("shortest","mechanical_q")
SEED = 2026112111
NATIVE_NEW_LIMIT = 2
DIAGNOSTIC_LIMIT = 1


def compile_trials(root, center_path, stem_protocol, weights_summary):
    from .joint_route_exec import FOLLOWUP

    rosterp,geometryp,screenp = (root/n for n in ("roster.json","geometry.json","screen.json"))
    scan,geom,screen,center,optics,weight = [read(p) for p in (rosterp,geometryp,screenp,center_path,stem_protocol,weights_summary)]
    require_hashes(scan["inputs"]|geom["inputs"]|screen["inputs"]|center["inputs"]|optics["inputs"])
    if (any(v["schema"]!=SEARCH for v in (scan,geom,screen)) or
            screen["inputs"].get(str(geometryp))!=file_hash(geometryp) or
            geom["inputs"].get(str(rosterp))!=file_hash(rosterp)):
        raise ValueError("Only the fixed, complete pose registration may schedule native experiments")
    ordinal = next(k for k in weight["settings"] if k["name"]==f"mechanical_projected_{SEEDS[0]}")
    models = Path(ordinal["checkpoint"])
    require_hashes({str(models):ordinal["sha256"]})
    stagep = Path(center["plan"])
    stage = read(stagep)
    require_hashes(stage["inputs"])
    route, = stage["routes"].values()
    sources = fingerprints([Path(__file__),Path(live.__file__),Path(value.__file__),
                            rosterp,geometryp,screenp,center_path,stem_protocol,weights_summary,stagep,models])
    directory = root/"missions"
    directory.mkdir(exist_ok=False)
    counts, trials, ledger = {},[],[]
    for task,geometric,planned in zip(scan["trials"],geom["records"],screen["records"],strict=True):
        tree = task["tree"]
        case = task["case"]
        if not tree==geometric["tree"]==planned["tree"] or case["site"]!=planned["site"]:
            raise ValueError("The selected park must preserve the registered fruit identity")
        index = planned["selected"]
        row = dict(tree=tree,site=case["site"],group=task["group"],ranked_parks=planned["count"],selected=index)
        ledger.append(row)
        if index is None:
            row["status"] = "no_robust_complete_chain"
            continue
        g = task["group"]
        n = counts.get(g,0)
        if n >= (NATIVE_NEW_LIMIT if g=="first_mobile_screen" else DIAGNOSTIC_LIMIT):
            row["status"] = "outside_preregistered_native_budget"
            continue
        counts[g] = n+1
        option,check = geometric["proposals"][index],planned["checks"][index]
        if not check["passed"] or index!=next(r["index"] for r in planned["checks"] if r["passed"]):
            raise ValueError("The first passing station may not be replaced")
        direction = check["grasp"]["passed"]["world_direction"]
        short = directory/f"tree_{tree:03d}"
        short.mkdir()
        ats = short/"routes.json"
        save(ats,dict(schema=SCHEMA,inputs=sources,padding_m=geom["padding_m"],radius_m=geom["radius_m"],
             selected_pose=index,rows=[option|dict(pose_index=index)]))
        cli = list(route["argv"])
        change(cli,"site",1,[case["site"]])
        for key,pose in (("start",option["ingress"]["selected"]["path"][0]),("park",option["park"]),
                         ("exit",option["egress"]["selected"]["path"][-1])):
            change(cli,key,3,map(str,pose))
        planp = short/"plan.json"
        save(planp,stage|dict(routes=dict(left=dict(argv=cli,site=case["site"],tree=tree,delta_m=route["delta_m"],
             side=None,context=None)),inputs=stage["inputs"]|sources|fingerprints([ats]),
             scope="Same native map, forward-only route and original VLA/closure invariants; this orchard station was selected before execution."))
        cent = short/"centering.json"
        save(cent,center|dict(plan=str(planp),inputs=center["inputs"]|sources|fingerprints([ats,planp])))
        guard = short/"guarded.json"
        save(guard,dict(schema=FOLLOWUP,centering=str(cent),screening=str(ats),
                        inputs=sources|fingerprints([cent,planp,ats]),scope="Same measured brake and cargo checks in each method."))
        order = list(MODES)[::(-1 if int(digest(SEED,"paired",tree),16)%2 else 1)]
        row["status"] = "scheduled"
        trials.append(row|dict(archive=case,order=order,park=option["park"],guard=str(guard),
                               guard_sha256=file_hash(guard),world_direction=direction))
    save(root/"trial.json",dict(schema=SCHEMA,inputs=sources,catalogue=scan["catalogue"],
         v27_optical_protocol=str(stem_protocol),weights=str(models),trials=trials,ledger=ledger,
         scope="Original-state optical cue registered before arrival. Independent physical software-only runs, no test-time model fitting."))
    print(json.dumps(dict(stations=ledger,scheduled=[r["tree"] for r in trials])),flush=True)


def trajectory_cost(tr):
    end = tr.points[-1].time_from_start
    duration = end.sec+end.nanosec*1e-9
    joints = np.asarray([p.positions for p in tr.points],dtype=float)
    if len(joints)<2 or duration<=0. or not np.isfinite(joints).all():
        raise ValueError("Native executed candidate needs a finite timed joint path")
    return dict(duration_s=duration,path_l1_rad=float(abs(np.diff(joints,axis=0)).sum()))


def adopt_certificate(target, cat, trial):
    from .anchored_reach import transport_angle
    from .chain_oracle import fruit_object

    chain = target.paper_chain
    arm,checks = target.arm,chain.checks
    def scout(model):
        observed = arm.wait_observation()
        arm.environment(observed)
        base = observed["base_in_world"]
        inverse = Rotation.from_quat(base[3:]).inv()
        nearby = []
        for s in cat["sites"]:
            world = np.asarray(s["socket_pose"][:3])
            if s["site"]==trial["site"] or max(abs(world[:2]-base[:2]))>1.50 or world[2]>1.7:
                continue
            shape = fruit_object(s["site"],inverse.apply(world-base[:3]),
                                 inverse*Rotation.from_euler("xyz",s["socket_pose"][3:]),s["stem_m"])
            nearby.append(shape)
        checks.apply(world=nearby)
        checks.target,checks.grasp,checks.stem,_ = chain.read_target(model)
        checks.inspect_start(arm.state())
        angular = transport_angle(trial["world_direction"],base,checks.grasp,checks.shoulder,checks.stem)
        proof = checks.check(*angular)
        arm.event("mobile_station_certificate_recheck",model=model,station=trial["selected"],observed_base=base,
                  angle_rad=angular,world_direction=trial["world_direction"],complete=proof["labels"]==[1]*4)
        arm.event("chain_candidate_verified",model=model,angle=angular,**proof)
        if proof["labels"]!=[1]*4 or checks.last_staging is None:
            raise RuntimeError("The actual settled station did not match the registered complete harvest approach")
        return checks.last_staging

    chain.scout_and_rank = scout


def checked(root):
    data = read(root/"trial.json")
    require_hashes(data["inputs"])
    if data["schema"]!=SCHEMA:
        raise ValueError("Not a frozen robust mobile wrist comparison")
    return data


def run(root, tree, mode, output):
    from . import joint_route_exec, mobile_trial, stem_transport_centered, stem_view_recovery
    from .park_reach_search import Wood

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("This is a simulated rover, not a connected controller")
    cfg = checked(root)
    trial, = [r for r in cfg["trials"] if r["tree"]==tree and mode in r["order"]]
    guard = Path(trial["guard"])
    require_hashes({str(guard):trial["guard_sha256"]})
    cat = read(Path(cfg["catalogue"]))
    forest = Wood(read(Path(cat["wood_cache"])))
    model = value.load_models(Path(cfg["weights"])) if mode=="mechanical_q" else None
    torch.set_num_threads(2)
    bank = {}
    old_c,old_choose = live.live_candidates,live.wrist.act

    def live_paths(checks, initial, home, cue, h, arm):
        actual = old_c(checks,initial,home,cue,h,arm)
        bank.clear()
        for index,(outbound,back,_,_) in actual.items():
            bank[value.source(h),index] = trajectory_cost(outbound)
            bank[index,value.HOME] = trajectory_cost(back)
        return actual

    def decide(_, episode, history, legal, visual):
        if mode=="shortest":
            return value.shortest(episode,history,bank,legal)
        return value.choose(model,episode,history,bank,legal,visual)

    def connected_rollout(_previous_handoff, destination):
        # V27 wraps the same fresh pre-vote optical check and the original CLOSE gate.
        original,base = stem_transport_centered.CenteredRollout,mobile_trial.MobilePick

        class AtStation(original):
            def run(self):
                return super().run(acquire=self.observe_views)

            def observe_views(self,target):
                live.acquire(target,cat,forest,trial,mode,model)
                adopt_certificate(target,cat,trial)

        class Marked(base):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.report["wrist_trial"] = dict(tree=tree,mode=mode,case_sha256=file_hash(root/"trial.json"))

        try:
            stem_transport_centered.CenteredRollout,mobile_trial.MobilePick = AtStation,Marked
            joint_route_exec.execute(guard,destination)
        finally:
            stem_transport_centered.CenteredRollout,mobile_trial.MobilePick = original,base

    old_hook = stem_view_recovery.wrist_handoff.execute
    try:
        live.live_candidates,live.wrist.act = live_paths,decide
        stem_view_recovery.wrist_handoff.execute = connected_rollout
        stem_view_recovery.execute(Path(cfg["v27_optical_protocol"]),output)
    finally:
        live.live_candidates,live.wrist.act = old_c,old_choose
        stem_view_recovery.wrist_handoff.execute = old_hook


def batch(root):
    cfg = checked(root)
    results = root/"runs"
    results.mkdir(exist_ok=False)
    for trial in cfg["trials"]:
        for mode in trial["order"]:
            name = f"tree_{trial['tree']:03d}_{mode}"
            destination = results/name
            argv = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--tree",str(trial["tree"]),
                    "--mode",mode,"--output",str(destination)]
            with destination.with_suffix(".log").open("x",buffering=1) as f:
                print(json.dumps(dict(name=name,state="started")),flush=True)
                code = subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
            save(destination.with_suffix(".exit.json"),dict(argv=argv,tree=trial["tree"],mode=mode,code=code))
            print(json.dumps(dict(name=name,code=code)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for n in ("root","center","optics","weights-summary","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=n=="root")
    p.add_argument("--tree",type=int)
    p.add_argument("--mode",choices=MODES)
    a = p.parse_args()
    if a.action=="freeze" and all((a.center,a.optics,a.weights_summary)):
        compile_trials(a.root,a.center,a.optics,a.weights_summary)
    elif a.action=="run" and all((a.tree,a.mode,a.output)):
        run(a.root,a.tree,a.mode,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        p.error("Provide the locked experiment options")


if __name__=="__main__":
    main()
