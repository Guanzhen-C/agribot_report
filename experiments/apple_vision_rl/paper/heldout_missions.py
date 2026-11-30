"""Compile and execute sealed paired-control mobile harvest missions."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_orchard import SCHEMA, SEED
from .joint_routes import change
from .joint_stations import digest, read, save


HERE = Path(__file__).resolve().parent
MODE_ORDER = ("control","temporal")
INITIAL_BATCH = 4


def build_argv(template, selected):
    argv = list(template)
    view = selected["view"]
    change(argv,"site",1,[selected["site"]])
    for key,value in (("context-site",view["context_site"]),("instruction-side",view["side"])):
        if value is None:
            i = argv.index("--"+key)
            del argv[i:i+2]
        else:
            change(argv,key,1,[value])
    poses = dict(start=selected["ingress"]["selected"]["path"][0],park=selected["park"],
                 exit=selected["egress"]["selected"]["path"][-1])
    for key, pose in poses.items():
        change(argv,key,3,pose)
    argv.remove("--cargo-pose-curve")
    return argv


def compile_study(root, centering_path, vla_plan, chain, detector):
    from .joint_route_exec import FOLLOWUP
    from .stem_transport_centered import SCHEMA as CENTERED

    roster_path, geometry_path, arm_path = (root/name for name in ("roster.json","geometry.json","arm_screen.json"))
    roster, geom, arm, center = (read(p) for p in (roster_path,geometry_path,arm_path,centering_path))
    for source in (roster,geom,arm,center):
        require_hashes(source["inputs"])
    if (roster["schema"]!=SCHEMA or geom["schema"]!=SCHEMA or arm["schema"]!=SCHEMA or center["schema"]!=CENTERED or
            any(str(p) not in roster["inputs"] for p in (vla_plan,chain,detector)) or
            geom["inputs"].get(str(roster_path))!=file_hash(roster_path) or
            arm["inputs"].get(str(geometry_path))!=file_hash(geometry_path)):
        raise ValueError("Invalid geometry and model lineage for the held-out cohort")
    old_path, stem_fit = Path(center["plan"]),Path(center["fit"])
    old, stem = read(old_path),read(stem_fit)
    require_hashes(old["inputs"]|stem["plan"])
    template = old["routes"]["left"]
    adapter_path = Path(template["argv"][template["argv"].index("--adapter")+1])
    vla_summary = vla_plan.parent/"summary.json"
    adaptation = read(vla_summary)
    if (adaptation["plan_sha256"]!=file_hash(vla_plan) or
            adaptation["models"][adapter_path.parent.name]["sha256"]!=file_hash(adapter_path)):
        raise ValueError("The adapted VLA checkpoint mismatches the withheld-tree plan")
    detector_dir = Path(template["argv"][template["argv"].index("--visual-fit")+1])
    detector_fit = read(detector_dir/"fit.json")
    detector_weight = detector_dir/detector_fit["variants"]["rgbd_counterfactual"]["file"]
    chain_weight = Path(template["argv"][template["argv"].index("--chain")+1])
    if detector.parent!=detector_dir or detector_fit["corpus_sha256"]!=file_hash(detector) or chain_weight.parent.parent!=chain.parent:
        raise ValueError("The active cameras and arm-ranking models must match the frozen tree splits")
    excluded = set.union(*(set(v) for v in roster["lineage"].values()))
    code_inputs = fingerprints([Path(__file__),HERE/"run_heldout_orchard.sh",HERE/"joint_route_exec.py",
                               HERE/"route_arc_control.py",HERE/"stem_transport_centered.py"])
    sources = fingerprints([roster_path,geometry_path,arm_path,centering_path,old_path,stem_fit,vla_summary,
                           adapter_path,detector_dir/"fit.json",detector_weight,chain_weight])|code_inputs
    mission_root = root/"missions"
    mission_root.mkdir(exist_ok=False)
    ledger, ready = [], []
    for tree_r,tree_g,tree_a in zip(roster["trials"],geom["records"],arm["records"],strict=True):
        tree = tree_r["tree"]
        examined = tree_a["checks"]
        index = tree_a["selected"]
        if tree!=tree_g["tree"] or tree!=tree_a["tree"] or tree in excluded or len(examined)!=len(tree_g["proposals"]):
            raise ValueError("A reserved tree or original candidate is missing")
        row = dict(tree=tree,rank=tree_r["rank"],geometry_counts=tree_g["counts"],arm_passes=sum(bool(r["passed"]) for r in examined))
        ledger.append(row)
        if index is None:
            row["status"] = "no_forward_view_proposal" if not examined else "no_robust_arm_plan"
            continue
        if examined[index]["passed"] is not True or index!=next(j for j,p in enumerate(examined) if p["passed"]):
            raise ValueError("Do not change the first passing candidate after observing outcomes")
        item = tree_g["proposals"][index]
        view = item["view"]
        if any(r["tree"] in excluded for group in view["views"] for r in group):
            raise ValueError("A target or contextual tree overlaps development or fitting")
        folder = mission_root/f"tree_{tree:03d}"
        folder.mkdir()
        screen = folder/"screen.json"
        save(screen,dict(schema=SCHEMA,inputs=sources,radius_m=geom["radius_m"],padding_m=geom["padding_m"],
                         selected_pose=index,rows=[item|dict(pose_index=index)]))
        route = view["side"] or "left"  # Selector key only; no side instruction is sent in a solo scene.
        plan = folder/"mobile_plan.json"
        save(plan,old|dict(inputs=old["inputs"]|sources|fingerprints([screen]),modes=list(MODE_ORDER),
            routes={route:dict(argv=build_argv(template["argv"],item),site=item["site"],context=view["context_site"],
                              tree=tree,side=view["side"],delta_m=template["delta_m"])},
            scope="Predeclared held-out tree, identical route and common measured wrist displacement in both modes."))
        c = folder/"centering.json"
        save(c,center|dict(plan=str(plan),inputs=center["inputs"]|sources|fingerprints([plan,screen])))
        runner = folder/"guarded.json"
        save(runner,dict(schema=FOLLOWUP,centering=str(c),screening=str(screen),inputs=sources|fingerprints([c,screen,plan]),
                         scope="Reuse the V24 guarded tracker in both modes, without altering the HIL software."))
        order = list(MODE_ORDER)
        if int(digest(SEED,"v25-order",tree),16)%2:
            order.reverse()
        row.update(status="scheduled",protocol=str(runner),site=item["site"],context=view["context_site"],side=view["side"],
                   park=item["park"],mode_order=order,protocol_sha256=file_hash(runner))
        ready.append(tree)
    save(root/"trial_plan.json",dict(schema=SCHEMA,inputs=sources,cohort=ledger,scheduled=ready,
         initial_batch=ready[:INITIAL_BATCH],
         scope="First robust pose per tree. Fresh simulator restart per condition. Never replace a failed run."))
    print(json.dumps(dict(scheduled=ready,initial_batch=ready[:INITIAL_BATCH])),flush=True)


def plans(root):
    cfg = read(root/"trial_plan.json")
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Wrong held-out trial plan")
    return cfg


def run(root, tree, mode, output):
    from . import joint_route_exec as tracking, stem_transport_mobile as stem

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("96","1"):
        raise ValueError("Use a private software-only mobile rollout")
    cfg = plans(root)
    row, = [r for r in cfg["cohort"] if r["tree"]==tree and r["status"]=="scheduled"]
    protocol = Path(row["protocol"])
    require_hashes({str(protocol):row["protocol_sha256"]})
    original = stem.run

    def selected_mode(plan, fit, route, _default_mode, directory):
        return original(plan,fit,route,mode,directory)

    try:
        stem.run = selected_mode
        tracking.execute(protocol,output)
    finally:
        stem.run = original


def batch(root, portion):
    cfg = plans(root)
    expected = cfg["initial_batch"] if portion=="initial" else cfg["scheduled"]
    directory = root/"runs"
    directory.mkdir(exist_ok=True)
    for row in cfg["cohort"]:
        tree = row["tree"]
        if tree not in expected:
            continue
        for mode in row["mode_order"]:
            name = f"tree_{tree:03d}_{mode}"
            trial, outcome = directory/name,directory/f"{name}_exit.json"
            if outcome.exists():
                continue
            if trial.exists():
                raise FileExistsError(f"Previous attempt has no exit ledger; preserve it: {trial}")
            argv = [sys.executable,"-m",__spec__.name,"run","--output",str(root),"--tree",str(tree),"--mode",mode,
                    "--directory",str(trial)]
            print(json.dumps(dict(tree=tree,mode=mode,state="started")),flush=True)
            with (directory/f"{name}.log").open("x",buffering=1) as stream:
                result = subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,check=False)
            save(outcome,dict(tree=tree,mode=mode,code=result.returncode,argv=argv,
                 inputs={str(root/"trial_plan.json"):file_hash(root/"trial_plan.json")},dir=str(trial)))
            print(json.dumps(dict(tree=tree,mode=mode,code=result.returncode)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest="action",required=True)
    seal,live,many = (stages.add_parser(k) for k in ("compile","run","batch"))
    for stage in (seal,live,many):
        stage.add_argument("--output",type=lambda x:Path(x).resolve(),required=True)
    for name in ("centering","vla-plan","chain","detector"):
        seal.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    live.add_argument("--tree",type=int,required=True)
    live.add_argument("--mode",choices=MODE_ORDER,required=True)
    live.add_argument("--directory",type=lambda x:Path(x).resolve(),required=True)
    many.add_argument("--portion",choices=("initial","all"),default="initial")
    a = p.parse_args()
    if a.action=="compile":
        compile_study(a.output,a.centering,a.vla_plan,a.chain,a.detector)
    elif a.action=="run":
        run(a.output,a.tree,a.mode,a.directory)
    else:
        batch(a.output,a.portion)


if __name__=="__main__":
    main()
