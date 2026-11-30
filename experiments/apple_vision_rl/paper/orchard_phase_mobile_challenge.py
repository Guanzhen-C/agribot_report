"""Test phase-gated recovery under a shared measured view displacement on new mobile trees."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_clearance_policy_pair import SCHEDULE, compile_case
from .orchard_factorized_schedule import installed
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_phase_gate import timing_reserve, wrap
from .orchard_phase_native import SCHEMA, VARIANT
from .orchard_pregrasp_value import ViewValue
from .stem_match_plan import pose_gap


STUDY = "native-phase-view-displacement-challenge-v1"
ROLES = ("native", "retreat", "learned")
CLOSER_M = .016
SEED = 2026112146


def nominate(report, design, reserves, excluded, layout):
    output = []
    trees = {r["tree"]:r for r in report["records"]}
    for row in design["rows"]:
        t,site = row["tree"],row["site"]
        if t not in trees:
            raise ValueError("This comparison requires completed visual and mechanical screening")
        info = trees[t]
        if info["site"] != site or info["methods"] != row["selected"]:
            raise ValueError("The source was not the original ranked and registered orchard")
        choices = sorted({tag for which in info["methods"].values() for tag in which})
        passed = []
        for tag in choices:
            route = reserves[tag]
            frame = report["parks"][tag]
            if (route["layout"],route["tree"],route["site"],frame["tree"],frame["site"]) != (layout,t,site,t,site):
                raise ValueError("Both route and arm certificates must refer to one unchanged tree")
            if frame["robust_joint"] and route["both_legs_clear_mm"] >= math.ceil(route["development_residual_example_mm"]):
                passed.append(dict(park=tag,reserve_mm=route["both_legs_clear_mm"],
                                   prior_modes=route["modes"]))
        pick = min(passed,key=lambda p:(-p["reserve_mm"],digest(SEED,t,p["park"])),default=None)
        status = "enrolled" if pick else "route_or_station_veto"
        if t in excluded:
            status,pick = "previous_mobile_exposure",None
        output.append(dict(tree=t,site=site,layout=layout,checked=len(choices),qualified=passed,chosen=pick,status=status))
    return output


def freeze(study,reserve,prior,center,optics,weights,bank,fit,root):
    held = study/"heldout_evaluation"
    lock = held/"locked_targets.json"
    previous = [read(f) for f in prior]
    seen = {r["tree"] for d in previous for r in d["rows"] if r.get("status") != "not_run"}
    geometry,obs,aux = map(read,(reserve,bank,fit))
    if str(bank) not in aux["inputs"]:
        raise ValueError("Use only the originally signed observation model and its earlier data")
    overhead = timing_reserve(obs)
    sources = fingerprints([Path(__file__),lock,reserve,center,optics,weights,bank,fit,*prior,
                            Path(__file__).with_name("orchard_phase_gate.py")])
    for d in [read(lock),geometry,obs,aux,*previous]:
        sources |= d["inputs"]
    layouts = {}
    index = {r["park"]:r for r in geometry["rows"]}
    registrations = []
    for fold in ("central_leader","open_v"):
        d = held/fold/"evaluation"
        ver,des = d/"verified.json",d/"nominations.json"
        result,nom = map(read,(ver,des))
        sources |= result["inputs"] | nom["inputs"] | fingerprints([ver,des])
        layouts[fold] = (ver,result)
        registrations.extend(nominate(result,nom,index,seen,fold))
    roster = [r for r in registrations if r["status"] == "enrolled"]
    if not roster:
        raise ValueError("No new mobile target satisfies the unchanged certificate")
    require_hashes(sources)
    root.mkdir(exist_ok=False,parents=True)
    scope = ("Controlled real 16 mm view approach before the first pregrasp inference; all three arms get the "
             "same intervention and retain the same original VLA, contact and safe loaded driving guards. "
             "Targets are new to mobile trials, but this is not natural-failure incidence.")
    jobs = []
    for row in sorted(roster,key=lambda r:digest(SEED,r["tree"],"case")):
        tree = row["tree"]
        path,report = layouts[row["layout"]]
        template, = compile_case(root,held,row,path,report,sources,center,optics,weights,("learned",))
        source = Path(template["branch"])
        work = Path(f"tree_{tree:03d}")/"learned"
        orig = (source/"comparison.json",source/work/"cohort.json",source/work/"trial.json")
        conf,cohort,trial = map(read,orig)
        signed = sources | template["inputs"] | trial["inputs"] | conf["inputs"]
        for role in sorted(ROLES,key=lambda m:digest(SEED,tree,m)):
            branch = root/f"tree_{tree:05d}"/f"phase_{role}"/"fresh_front"
            (branch/work).mkdir(parents=True)
            c,h,t = branch/"comparison.json",branch/work/"cohort.json",branch/work/"trial.json"
            save(c,conf | dict(inputs=signed,scope=scope,phase_schema=SCHEMA,phase_role=role,
                               phase_fit=str(fit),phase_overhead=overhead,study=STUDY,closer_m=CLOSER_M))
            save(h,cohort)
            save(t,trial | dict(inputs=signed|fingerprints([c,h])))
            jobs.append({k:template[k] for k in ("layout","tree","site","park")} |
                        dict(role=role,branch=str(branch),inputs=fingerprints([c,h,t]),independent=True,
                             previous_reason="no_mobile_observation",condition="controlled_closer"))
    save(root/"protocol.json",dict(schema=SCHEMA,study=STUDY,scope=scope,inputs=sources,runs=jobs,
          registration=registrations,scores=str(bank),fit=str(fit),oversight_s=overhead,closer_m=CLOSER_M))
    print(json.dumps(dict(registered=[(r["tree"],r["chosen"]["park"]) for r in roster],episodes=len(jobs))),flush=True)


def challenged(base):
    from agribot_hil_apple.harvest import pose
    from .stem_transport_data import rgbd

    class Challenge(base):
        def frame(self,key):
            step,_,wrist,overview = key
            proof = unique(self.arm.report["events"],"native_optical_joint_sync",step=step,
                           depth_stamp_ns=wrist,accepted=True)
            if not proof:
                return super().frame(key)
            path = Path(proof["frame"])
            with np.load(path,allow_pickle=False) as raw:
                if int(raw["overview_stamp_ns"]) != overview:
                    raise ValueError("The requested overview does not belong to the native synchronized frame")
            require_hashes({str(path):proof["sha256"]})
            return rgbd(path)

        def observe(self,step,suffix="",after=None):
            if self.phase == "pregrasp" and not suffix and not getattr(self,"phase_challenged",False):
                arm = self.arm
                self.phase_challenged = True
                before = self.current()
                park = arm.wait_observation()["base_in_world"]
                stage = [*self.target,*self.q]
                gap = pose_gap(before,stage)
                axis = np.asarray(self.direction,dtype=float)
                if (self.recording or self.close_stamp is not None or not arm.parking_engaged or
                        gap[0] > .0015 or gap[1] > .012 or abs(np.linalg.norm(axis)-1.) > 1e-6):
                    raise RuntimeError("Need an actual certified open parked pregrasp for view stress")
                target = before.copy()
                target[:3] += CLOSER_M*axis
                start = arm.state()
                trajectory = arm.cartesian(start,pose(target[:3],target[3:]))
                t0 = arm.get_clock().now().nanoseconds
                actual,err = self._move_checked(trajectory,start,target[:3],target[3:],park)
                arm.event("phase_challenge_position", step=step,model=self.model,
                          initial=before.tolist(),measured=actual.tolist(),target=target.tolist(),base=park,
                          axis=axis.tolist(),position_error_m=err,request_m=CLOSER_M,
                          begin_ns=t0,present_ns=arm.get_clock().now().nanoseconds)
            return super().observe(step,suffix,after)

    return Challenge


@contextmanager
def install(role,overhead,network):
    from . import orchard_deadline_harvest

    with installed(SCHEDULE):
        prior = orchard_deadline_harvest.bridge

        def attach(base,cfg):
            cls = challenged(prior(base,cfg))
            return cls if role == "native" else wrap(cls,role,overhead,network)

        orchard_deadline_harvest.bridge = attach
        try:
            yield
        finally:
            orchard_deadline_harvest.bridge = prior


def run(branch,out):
    from .orchard_wrist_reacquisition import run as trial

    cfg = read(branch/"comparison.json")
    require_hashes(cfg["inputs"])
    role = cfg["phase_role"]
    if ((os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY")) != ("96","1") or
            cfg["study"] != STUDY or cfg["closer_m"] != CLOSER_M or role not in ROLES):
        raise ValueError("Run only a fixed local simulation challenge")
    value = ViewValue(Path(cfg["phase_fit"]),VARIANT) if role == "learned" else None
    with install(role,cfg["phase_overhead"],value):
        trial(branch,out)


def batch(root):
    p = read(root/"protocol.json")
    require_hashes(p["inputs"])
    for job in p["runs"]:
        require_hashes(job["inputs"])
        tag = f"tree_{job['tree']:03d}"
        branch = Path(job["branch"])
        path = branch/tag/"learned"/"runs"/f"{tag}_{WRIST_MODE}"
        receipt = path.with_suffix(".exit.json")
        if receipt.is_file():
            continue
        path.parent.mkdir(exist_ok=True)
        cmd = [sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(path)]
        print(json.dumps(dict(tree=job["tree"],role=job["role"],stage="start")),flush=True)
        with path.with_suffix(".log").open("x",buffering=1) as fp:
            rc = subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(receipt,dict(argv=cmd,tree=job["tree"],mode=WRIST_MODE,code=rc))
        print(json.dumps(dict(tree=job["tree"],role=job["role"],exit=rc)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for k in ("root","study","reserve","center","optics","weights","bank","fit","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--prior",nargs="+",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.action == "freeze" and all((a.study,a.reserve,a.prior,a.center,a.optics,a.weights,a.bank,a.fit)):
        freeze(a.study,a.reserve,a.prior,a.center,a.optics,a.weights,a.bank,a.fit,a.root)
    elif a.action == "batch":
        batch(a.root)
    elif a.action == "run" and a.output:
        run(a.root,a.output)
    else:
        p.error("Supply the frozen screening inputs or the registered branch and output")
