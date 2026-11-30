"""A preregistered mobile contrast for the previously measured wrist-aim mechanism."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_routes import change
from .joint_stations import digest, read, save
from .orchard_factorized_schedule import FACTORS, SCHEMA as FACTOR_SCHEMA
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_oblique_closed_loop import SCHEMA as PARKED_SCHEMA


SCHEMA = "native-mobile-oblique-return-contrast-v1"
SEED = 2026112148
METHOD = "learned"
SCHEDULE = "combined"
ROLES = ("native", "retreat", "oblique_plus", "aimed_plus")
DEFAULT_ROUTE = "conservative"


def certify_routes(row, park, radius, label):
    from .route_arc_control import ForwardArc

    if label not in ("original","conservative"):
        raise ValueError("Use one of the precomputed forward routes")
    routes = row["routes"][label]
    if row["park"]!=park or not routes["clears_both"]:
        raise ValueError("Both paths must be cleared at the exact registered park")
    selected = {}
    for leg,end in (("ingress",-1),("egress",0)):
        r = routes[leg]
        p = r["path"]
        if (not r["adjacent_curvatures_clear"] or len(p)<2 or p[end]!=park or
                not 1.6<=r["arc_length_m"]<=1.7 or
                not np.isfinite(p).all() or abs(r["curvature_m_inv"])>1./radius):
            raise ValueError("The reserved leg is not a checked forward arc at this park")
        model = ForwardArc(tuple(p[0]),r["arc_length_m"],r["curvature_m_inv"],radius)
        if math.dist(model.goal,p[-1])>1e-8:
            raise ValueError("Registered curvature and measured path endpoints disagree")
        selected[leg] = r
    return selected


def freeze(source, route_home, screen, parked, root, route_label=DEFAULT_ROUTE):
    original = read(source/"comparison.json")
    par_path = parked/"protocol.json"
    example, completed = read(par_path), read(parked/"verified.json")
    tree,site = example["tree"],example["site"]
    work = Path(f"tree_{tree:03d}")/METHOD
    before = source/work
    t,q = before/"trial.json",before/"cohort.json"
    trial, cohort, certificate = read(t),read(q),read(screen)
    case, = trial["trials"]
    if (example["schema"]!=PARKED_SCHEMA or completed["tree"]!=tree or
            not any(r["role"]=="aimed_plus" and r["completed"] and r["retry"]["restored"] for r in completed["rows"]) or
            not all(r["role"]!="oblique_plus" or not r["completed"] for r in completed["rows"]) or
            (case["tree"],case["site"],original["selected_case"])!=(tree,site,dict(tree=tree,method=METHOD)) or
            original["reacquisition_mode"]!="aim_only"):
        raise ValueError("Use the original nominal scene and previously verified observation mechanism")
    guard_path = Path(case["guard"])
    require_hashes({str(guard_path):case["guard_sha256"]})
    legacy_guard = read(guard_path)
    legacy_center = Path(legacy_guard["centering"])
    cent = read(legacy_center)
    new_plan = route_home/"plan.json"
    new_survey = route_home/"routes.json"
    template, survey = read(new_plan),read(new_survey)
    r0, = survey["rows"]
    r, = [r for r in certificate["rows"] if (r["tree"],r["site"])==(tree,site)]
    if (r0["site"],r0["park"])!=(site,case["park"]):
        raise ValueError("The mobile template changes the parked target")
    selected = certify_routes(r,case["park"],survey["radius_m"],route_label)
    if (r["routes"]["original"]["padding_m"]!=survey["padding_m"] or
            round(1000*(r["routes"]["conservative"]["padding_m"]-survey["padding_m"]))!=certificate["extra_reserve_mm"]):
        raise ValueError("The unchanged controller footprint differs from the prior clearance assay")

    code = Path(__file__).parent
    proofs = [Path(__file__),code/"orchard_oblique_closed_loop.py",code/"orchard_measured_repair.py",
              code/"orchard_factorized_schedule.py",code/"joint_route_exec.py",code/"route_arc_control.py",
              source/"comparison.json",t,q,screen,par_path,parked/"verified.json",guard_path,legacy_center,new_plan,new_survey]
    files = fingerprints(proofs)|example["inputs"]|completed["inputs"]|certificate["inputs"]
    for manifest in (original,trial,cohort,legacy_guard,cent,template,survey):
        files |= manifest["inputs"]
    require_hashes(files)

    route = template["routes"]["left"]
    cli = list(route["argv"])
    needed = {"--record-contacts","--record-video","--wood-overlay","--pregrasp-retry","--verify-map-path"}
    if (not needed.issubset(cli) or "--parked-only" in cli or cli[cli.index("--site")+1]!=site or
            cli[cli.index("--adapter")+1]!=example["adapter"] or cli[cli.index("--catalog")+1]!=trial["catalogue"]):
        raise ValueError("The original mobile template must use the same native camera model, geometry and recording")
    for flag,pose in (("start",selected["ingress"]["path"][0]),("park",r["park"]),
                      ("exit",selected["egress"]["path"][-1])):
        change(cli,flag,3,pose)
    shared = root/"shared"
    shared.mkdir(parents=True,exist_ok=False)
    locks = plans, center, guard, routes = [shared/(x+".json") for x in ("plan","centering","guarded","routes")]
    route_rec = r0|{part:r0[part]|dict(selected=val) for part,val in selected.items()}
    save(routes,survey|dict(inputs=files,rows=[route_rec],route_label=route_label,
                            prior_extra_reserve_mm=certificate["extra_reserve_mm"]))
    save(plans,template|dict(inputs=files|fingerprints([routes]),routes=dict(left=route|dict(argv=cli))))
    save(center,cent|dict(plan=str(plans),inputs=files|fingerprints([routes,plans])))
    save(guard,legacy_guard|dict(centering=str(center),screening=str(routes),inputs=files|fingerprints([routes,plans,center])))
    facts = files|fingerprints(locks)
    frozen = case|dict(guard=str(guard),guard_sha256=file_hash(guard))
    consult, = cohort["rows"]
    evidence, = original["rows"]
    start = selected["ingress"]["path"][0]
    scope = ("Previously exposed same-fruit mobile mechanism, not independent generalization. "
             "Same safe route and camera identity, unchanged VLA, geometry and physical harvest controls. "
             "No induced phase failure and no replayed image may authorize an action.")
    jobs = []
    order = sorted(ROLES,key=lambda a:digest(SEED,tree,a))
    for i, roles in enumerate((order,order[::-1])):
        for role in roles:
            ident = f"r{i}_{role}"
            branch = root/ident/"aim_only"
            folder = branch/work
            folder.mkdir(parents=True)
            c,h,m = branch/"comparison.json",folder/"cohort.json",folder/"trial.json"
            save(c, original|dict(inputs=facts,rows=[evidence|dict(order=[METHOD],perturbed_start=start)],
                                   factor_schema=FACTOR_SCHEMA,factor_role=SCHEDULE,factor_flags=list(FACTORS[SCHEDULE]),
                                   stage_schema=SCHEMA,role=role,scope=scope))
            save(h,cohort|dict(inputs=facts,rows=[consult|dict(perturbed_start=start)]))
            save(m,trial|dict(trials=[frozen],inputs=facts|fingerprints([c,h]),scope=scope))
            jobs.append(dict(id=ident,tree=tree,site=site,role=role,block=i,branch=str(branch),inputs=fingerprints([c,h,m])))
    save(root/"protocol.json",dict(schema=SCHEMA,seed=SEED,inputs=facts,park=r["park"],site=site,tree=tree,
         adapter=example["adapter"],route_file=str(routes),jobs=jobs,scope=scope,route_label=route_label))
    print(json.dumps(dict(tree=tree,site=site,route=route_label,order=[j["id"] for j in jobs])),flush=True)


def matched_frame(base):
    from .stem_transport_data import rgbd

    class MeasuredFrame(base):
        def frame(self,key):
            step,_,wrist,overview = key
            proof = unique(self.arm.report["events"],"native_optical_joint_sync",step=step,
                           depth_stamp_ns=wrist,accepted=True)
            if not proof:
                raise RuntimeError("An original VLA exposure is missing measured open-jaw synchronization")
            p = Path(proof["frame"])
            require_hashes({str(p):proof["sha256"]})
            with np.load(p,allow_pickle=False) as im:
                if int(im["overview_stamp_ns"])!=overview:
                    raise ValueError("The overview does not match the checked wrist exposure")
            return rgbd(p)

    return MeasuredFrame


@contextmanager
def installed(role):
    from . import orchard_measured_repair as measured
    from .orchard_factorized_schedule import installed as schedule
    from .orchard_oblique_closed_loop import gate

    with schedule(SCHEDULE):
        capture = measured.gated_capture

        def attach(base):
            # This must surround the original camera/joint wrappers. All initial,
            # retry and returned exposures travel through those same wrappers.
            camera = matched_frame(capture(base))
            return camera if role=="native" else gate(camera,role)

        measured.gated_capture = attach
        try:
            yield
        finally:
            measured.gated_capture = capture


def out_path(job):
    tree = job["tree"]
    return Path(job["branch"])/f"tree_{tree:03d}"/METHOD/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"


def run(root, ident):
    from .orchard_wrist_reacquisition import run as native

    protocol = read(root/"protocol.json")
    require_hashes(protocol["inputs"])
    if protocol["schema"]!=SCHEMA or (os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Only the registered private Gazebo study can use this controller")
    job, = [j for j in protocol["jobs"] if j["id"]==ident]
    require_hashes(job["inputs"])
    branch = Path(job["branch"])
    c = read(branch/"comparison.json")
    if c["role"]!=job["role"] or c["role"] not in ROLES or c["stage_schema"]!=SCHEMA:
        raise ValueError("The sealed treatment changed")
    with installed(job["role"]):
        native(branch,out_path(job))


def batch(root, block=None):
    from .collect import simulation_slot

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for job in cfg["jobs"]:
            if block is not None and job["block"]!=block:
                continue
            require_hashes(job["inputs"])
            out = out_path(job)
            end, log = out.with_suffix(".exit.json"), out.with_suffix(".log")
            if end.is_file():
                continue
            out.parent.mkdir(exist_ok=True)
            cli = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--job",job["id"]]
            print(json.dumps(dict(job=job["id"],role=job["role"],stage="start")),flush=True)
            with log.open("x",buffering=1) as stream:
                code = subprocess.run(cli,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
            save(end,dict(argv=cli,tree=job["tree"],mode=WRIST_MODE,code=code))
            print(json.dumps(dict(job=job["id"],role=job["role"],exit_code=code)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for name in ("root","source","route-home","screen","parked"):
        p.add_argument("--"+name,required=name=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--route",default=DEFAULT_ROUTE,choices=("conservative","original"))
    p.add_argument("--job")
    p.add_argument("--block",type=int,choices=(0,1))
    a = p.parse_args()
    if a.action=="freeze" and all((a.source,a.route_home,a.screen,a.parked)):
        freeze(a.source,a.route_home,a.screen,a.parked,a.root,a.route)
    elif a.action=="batch":
        batch(a.root,a.block)
    elif a.action=="run" and a.job:
        run(a.root,a.job)
    else:
        p.error("Provide the sealed route/phase evidence or an enrolled episode")
