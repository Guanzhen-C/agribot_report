"""Prospective full-task learned-vs-pitch comparison at fixed native orchard fruit."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import digest, read, save
from .mobile_harvest_search import SCHEMA as ARM_SCHEMA, canopy_point
from .orchard_pose_transport import SCHEMA,SEED


METHODS=("pitch","learned")
WRIST_MODE="mechanical_q"
PAIR_BUDGET=2


def case_order(tree):
    return METHODS[::-1] if int(digest(SEED,"native-first",tree),16)%2 else METHODS


def capture(root,out):
    from .body_capture import observe,render_scene
    from .broad_wrist_cohort import visible_prompt

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("Mount the private local Gazebo optical probe")
    registry,bank=root/"registration.json",root/"mechanics.json"
    cfg,screen=read(registry),read(bank)
    require_hashes(cfg["inputs"]|screen["inputs"])
    catalogue=Path(cfg["catalogue"])
    cat=read(catalogue)
    require_hashes(cat["fingerprints"])
    items={s["site"]:s for s in cat["sites"]}
    out.mkdir(parents=True,exist_ok=False)
    world=out/"world.sdf"
    render_scene(Path(cat["source"]),world,True)
    rows=[]; signed={}
    from .survey import Probe
    import rclpy
    from simulate import gazebo
    from .collect import simulation_slot

    with simulation_slot():
        rclpy.init()
        probe=Probe()
        try:
            with gazebo(out,out/"gazebo.log") as (process,_):
                probe.wait_for_simulator()
                for r in screen["records"]:
                    if r["split"]!="test":
                        continue
                    selected=r["selected"]
                    evidence={k:r[k] for k in ("tree","site","split","stratum","previous_wrist_collection")}
                    rows.append(evidence)
                    evidence["status"]="no_two_action_station"
                    if not selected or len(selected["actions"])<2:
                        continue
                    if process.poll() is not None:
                        raise RuntimeError("The native front camera stopped before the census completed")
                    item=items[r["site"]]
                    obs,_=observe(probe,dict(base=selected["station"]["base"]),item)
                    eye=obs["measured_base"]
                    cue=visible_prompt(obs["rgb"],obs["depth_m"],obs["camera_in_base"],obs["fov"],canopy_point(item,eye))
                    path=out/f"tree_{r['tree']:03d}.npz"
                    np.savez_compressed(path,**obs)
                    signed |= fingerprints([path])
                    evidence.update(status="captured" if cue is not None else "unpromptable",base=eye,
                                    front_path=str(path),front_sha256=file_hash(path))
                    if cue is not None:
                        evidence.update(pixel=cue[0],cue=cue[1].tolist())
                    print(json.dumps(dict(tree=r["tree"],status=evidence["status"])),flush=True)
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
    save(out/"summary.json",dict(schema=SCHEMA,rows=rows,inputs=signed|fingerprints([registry,bank,catalogue,world,Path(__file__)]),
           scope="Actual mounted RGB-D at the fixed certified nominal stop; no policy outcomes used for trial admission."))


def compile(root,prompts,forecast,center,optics,weights,out):
    from . import mobile_harvest_trials as pipeline

    registry,arms=root/"registration.json",root/"mechanics.json"
    reg,bank,images,fit=[read(p) for p in (registry,arms,prompts,forecast)]
    require_hashes(reg["inputs"]|bank["inputs"]|images["inputs"]|fit["inputs"]|fit["weights"])
    if images["schema"]!=SCHEMA or images["inputs"].get(str(arms))!=file_hash(arms):
        raise ValueError("Use only this registration's untouched mechanically nominated parks")
    fitted={k:v for k,v in fit["weights"].items() if "/learned_projected_" in k}
    if len(fitted)!=3:
        raise ValueError("The original projected-forecast ensemble is required")
    enrolled={r["tree"]:r for r in bank["records"]}
    rows=[]; chosen=[]; geometries=[]; guards=[]; offered={}
    for cue in images["rows"]:
        n=cue["tree"]
        if cue["split"]!="test" or n in fit["training_trees"]:
            raise ValueError("Prospective native tests must not overlap fit trees")
        selected=enrolled[n]["selected"]
        if cue["status"]!="captured" or len(chosen)>=PAIR_BUDGET:
            rows.append(cue|dict(final_status=cue["status"] if cue["status"]!="captured" else "outside_fixed_pair_budget"))
            continue
        if selected["station"]["site"]!=cue["site"]:
            raise ValueError("The proposed native fruit changed after registration")
        chosen.append(dict(tree=n,group="first_mobile_screen",case=cue))
        park=selected["station"]
        geometries.append(dict(tree=n,site=cue["site"],proposals=[park]))
        pose=Rotation.from_quat(park["base"][3:])
        picks=[dict(index=a["index"],world_direction=pose.apply(a["approach_direction_in_base"]).tolist(),
              nominal_planned_cost_s=a["approach_duration_s"]) for a in selected["actions"]]
        offered[n]=picks
        guards.append(dict(tree=n,site=cue["site"],count=1,selected=0,checks=[dict(index=0,passed=True,
                      grasp=dict(passed=dict(world_direction=picks[0]["world_direction"])))]))
        rows.append(cue|dict(final_status="scheduled",condition=dict(light="native_daylight",ingress_delta_m=0.),
             perturbed_start=park["ingress"]["selected"]["path"][0],order=case_order(n)))
    out.mkdir(parents=True,exist_ok=False)
    files=fingerprints([Path(__file__),registry,arms,prompts,forecast,center,optics,weights])|fitted
    manifest=out/"comparison.json"
    save(manifest,dict(schema=SCHEMA,inputs=files,rows=rows,checkpoints=fitted,bank=offered,
              scope="Frozen earlier V32 model vs pitch on first promptable registered test trees; equal legal actions. "
                    "No terminal RGB-D label or per-policy performance is used for admission."))
    if not chosen:
        print("No new tree passed the fixed native criteria",flush=True)
        return
    rp=out/"roster.json"
    gp=out/"geometry.json"
    sp=out/"screen.json"
    shared=files|fingerprints([manifest])
    save(rp,dict(schema=ARM_SCHEMA,inputs=shared,catalogue=reg["catalogue"],trials=chosen))
    save(gp,dict(schema=ARM_SCHEMA,inputs=shared|fingerprints([rp]),records=geometries,padding_m=reg["padding_m"],radius_m=reg["radius_m"]))
    save(sp,dict(schema=ARM_SCHEMA,inputs=shared|fingerprints([gp]),records=guards))
    pipeline.compile_trials(out,center,optics,weights)
    plans=pipeline.checked(out)
    by_tree={j["tree"]:j for j in plans["trials"]}
    for row in rows:
        n=row["tree"]
        if row["final_status"]!="scheduled":
            continue
        for method in row["order"]:
            home=out/f"tree_{n:03d}"/method
            home.mkdir(parents=True)
            condition=home/"cohort.json"
            save(condition,dict(inputs=shared,rows=[row|dict(status="scheduled")]))
            spec=by_tree[n]|dict(order=[WRIST_MODE])
            save(home/"trial.json",plans|dict(inputs=plans["inputs"]|shared|fingerprints([condition]),trials=[spec]))
    print(json.dumps(dict(count=len(chosen),trees=[j["tree"] for j in chosen])),flush=True)


def run(root,tree,method,output):
    from . import joint_route_exec,stem_transport_centered,terminal_view_online
    from .orchard_transfer_trials import run as native
    from .terminal_view_departure import hook
    from .terminal_view_switch import bridge

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Native trial is only for the private local software simulation")
    data=read(root/"comparison.json")
    require_hashes(data["inputs"])
    home=root/f"tree_{tree:03d}"/method
    guard=read(Path(read(home/"trial.json")["trials"][0]["guard"]))
    routes=read(Path(guard["screening"]))
    route,=routes["rows"]
    outbound=route["egress"]["selected"]
    bank=dict(offered=data["bank"][str(tree)],checkpoints=data["checkpoints"] if method=="learned" else {})
    nets,width=terminal_view_online.load(data["checkpoints"]) if method=="learned" else ([None],10)
    model,preview=joint_route_exec.ForwardArc,joint_route_exec.preview_arc
    center=stem_transport_centered.CenteredRollout
    scoring=terminal_view_online.output_scores
    with output.with_name(output.name+".endpoint.jsonl").open("x",buffering=1) as stream:
        try:
            if method=="pitch":
                terminal_view_online.output_scores=lambda net,cases,n:np.array([c["actual_angles"][1] for c in cases])
            stem_transport_centered.CenteredRollout=terminal_view_online.attach(
                center,dict(alternate={}),bank,bridge,nets,width)
            joint_route_exec.ForwardArc,joint_route_exec.preview_arc=hook(outbound["path"][0],stream)
            native(home,tree,WRIST_MODE,output)
        finally:
            stem_transport_centered.CenteredRollout=center
            joint_route_exec.ForwardArc,joint_route_exec.preview_arc=model,preview
            terminal_view_online.output_scores=scoring


def batch(root):
    cfg=read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    for r in cfg["rows"]:
        if r["final_status"]!="scheduled":
            continue
        tree=r["tree"]
        for method in r["order"]:
            home=root/f"tree_{tree:03d}"/method/"runs"
            home.mkdir()
            output=home/f"tree_{tree:03d}_{WRIST_MODE}"
            argv=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--tree",str(tree),
                  "--method",method,"--output",str(output)]
            print(json.dumps(dict(tree=tree,method=method,status="started")),flush=True)
            with output.with_suffix(".log").open("x",buffering=1) as fp:
                code=subprocess.run(argv,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
            save(output.with_suffix(".exit.json"),dict(argv=argv,tree=tree,mode=WRIST_MODE,code=code))
            print(json.dumps(dict(tree=tree,method=method,code=code)),flush=True)


def audit(root,out):
    from .live_mechanical_audit import audit_one
    from .mobile_harvest_trials import checked
    from .orchard_transfer_evidence import first_failure,material_check
    from .stem_transport_fit import get_terminal
    from .stem_view_result import audit as audit_motion
    from .terminal_view_online import load,output_scores

    cfg=read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    nets,width=load(cfg["checkpoints"])
    files=fingerprints([root/"comparison.json",Path(__file__)])
    results=[]
    for row in cfg["rows"]:
        tree=row["tree"]
        if row["final_status"]!="scheduled":
            continue
        for method in row["order"]:
            home=root/f"tree_{tree:03d}"/method
            case,=checked(home)["trials"]
            view=audit_one(home,tree,WRIST_MODE,case["archive"],files)
            path=Path(view["directory"])
            signed=material_check(path,row,view["process_exit"],files)
            guard=read(Path(case["guard"]))
            center=read(Path(guard["centering"]))
            fitting=read(Path(center["fit"]))
            state=audit_motion(path,view["process_exit"],row["site"],get_terminal(Path(fitting["late"])),files)
            events=read(path/"harvest.json")["events"] if (path/"harvest.json").is_file() else []
            decision=unique(events,"online_terminal_forecast_choice")
            recert=unique(events,"advance_direction_rechecked")
            accepted=unique(events,"task_policy_step",action="ADVANCE",accepted=True)
            if decision:
                require_hashes(decision["early_frames"])
                files |= decision["early_frames"]
                legal=[x for x in decision["measurements"] if "learned_score" in x]
                scores=(np.mean([output_scores(net,legal,width) for net in nets],axis=0) if method=="learned" else
                        np.array([x["actual_angles"][1] for x in legal]))
                winner=legal[int(np.argmax(scores))]
                if (not np.allclose(scores,[x["learned_score"] for x in legal],atol=1.e-7,rtol=0.) or
                    decision["choice"]!=winner["index"] or (recert and recert["direction"]!=winner["world_direction"]) or
                    not accepted or not accepted["sim_time"]<=decision["sim_time"]):
                    raise ValueError("The measured direction did not follow the declared predictor")
            if state["full_task"] and (not signed or not decision or not recert or recert["proof"]["labels"]!=[1]*4):
                raise ValueError("Full native success needs all phase-dependent direction evidence")
            cert=unique(events,"mobile_station_certificate_recheck")
            results.append(dict(tree=tree,method=method,view=view,decision=decision,motion=state,
                                outcome=first_failure(state,view,cert)))
    counts={m:dict(cases=sum(r["method"]==m for r in results),success=sum(r["method"]==m and r["motion"]["full_task"] for r in results),
                   by_outcome=Counter(r["outcome"] for r in results if r["method"]==m)) for m in METHODS}
    save(out,dict(inputs=files,registered=cfg["rows"],results=results,counts=counts,scope=cfg["scope"]))
    print(json.dumps(counts),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("capture","freeze","run","batch","audit"))
    for name in ("root","prompts","forecast","center","optics","weights","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="root")
    p.add_argument("--tree",type=int)
    p.add_argument("--method",choices=METHODS)
    a=p.parse_args()
    if a.action=="capture":
        capture(a.root,a.output)
    elif a.action=="freeze":
        compile(a.root,a.prompts,a.forecast,a.center,a.optics,a.weights,a.output)
    elif a.action=="run":
        run(a.root,a.tree,a.method,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        audit(a.root,a.output)


if __name__=="__main__":
    main()
