"""Stage a local, measured contact recovery without changing native custody gates."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np

from . import orchard_contact_truth as truth, orchard_cylindrical_center as cylinder
from . import orchard_capture_reserve_study as reserve, orchard_guarded_mobile as mobile
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_oblique_mobile import METHOD, out_path
from .stem_transport_data import input_only, rgbd


SCHEMA = "physical-radius-closure-estimator-recovery-v64"


def select(original,proposed,started):
    if original.get("valid") and proposed.get("valid"):
        return proposed,True,"calibrated_cylinder"
    if started:
        return dict(valid=False,reason="A cylinder-based correction requires a fresh cylinder witness"),True,"lost_cylinder"
    return original,False,"original"


def anchors(events,observed,model,cutoff):
    f = []
    context = []
    for a in observed:
        found = unique(events,"guarded_fresh_anchor_observed",frame=a["path"],detected=True)
        proof = unique(events,"native_optical_joint_sync",frame=a["path"],accepted=True)
        if not (found and proof and found["stamp"]==proof["depth_stamp_ns"]==a["stamp"] and
                proof["sha256"]==a["sha256"]):
            raise ValueError("Cylinder inference cannot replace either original signed wrist landmark")
        require_hashes({a["path"]:a["sha256"]})
        context.append(dict(frame=a["path"],sha256=a["sha256"],remaining_m=found["distance_m"],stamp=a["stamp"]))
        f.append(input_only(rgbd(Path(a["path"])),found["distance_m"]))
    return cylinder.mapped(f,model,cutoff),context


@contextmanager
def install():
    from . import stem_transport_centered, stem_view_recovery

    original = stem_view_recovery.execute

    def decorate(base):
        class VerifiedCylinder(base):
            cylinder_started = False
            cylinder_frames = None

            def infer(self,evidence):
                old = super().infer(evidence)
                start = time.monotonic_ns()
                formed = dict(valid=False,reason="No valid original phase and independent evidence")
                if (old.get("valid") and self.phase=="at_stem" and self.arm.parking_engaged and
                        len(self.anchors)==2 and all(q is not None for q in self.anchors)):
                    if self.cylinder_frames is None:
                        config = self.axis_head
                        self.cylinder_frames = anchors(self.arm.report["events"],self.anchors,
                                                       config["early"],config["early_cutoff"])
                    rows,ctx = self.cylinder_frames
                    x, = cylinder.mapped([evidence],*self.axis_head["late"])
                    formed = cylinder.estimate(rows,x,old)
                else:
                    ctx = []
                before = self.cylinder_started
                answer,self.cylinder_started,role = select(old,formed,before)
                with (self.directory/"cylinder_center.jsonl").open("a",buffering=1) as stream:
                    stream.write(json.dumps(dict(frame=evidence["frame"],sha256=evidence["sha256"],stamp=evidence["stamp"],
                        supported=ctx,original=old,formed=formed,decision=answer,source=role,before=before,
                        duration_ms=(time.monotonic_ns()-start)*1e-6))+"\n")
                return answer

        return VerifiedCylinder

    def execute(protocol,output):
        handoff = stem_view_recovery.wrist_handoff.execute

        def compose(*args,**kwargs):
            # This is after RecoverStem has installed its own infer method.
            base = stem_transport_centered.CenteredRollout
            if "RecoverStem" not in base.__qualname__:
                raise RuntimeError("The final native at-stem model was not installed")
            stem_transport_centered.CenteredRollout = decorate(base)
            try:
                return handoff(*args,**kwargs)
            finally:
                stem_transport_centered.CenteredRollout = base

        stem_view_recovery.wrist_handoff.execute = compose
        try:
            return original(protocol,output)
        finally:
            stem_view_recovery.wrist_handoff.execute = handoff

    stem_view_recovery.execute = execute
    try:
        yield
    finally:
        stem_view_recovery.execute = original


def freeze(previous,replay,out):
    table = previous/"audited/contact_geometry.json"
    observed,offline = read(table),read(replay)
    base = next(r for r in observed["rows"] if r["id"]=="shallower_park")
    control = next(r for r in observed["rows"] if r["id"]=="wider_park")
    if (base["status"]!="measured" or control["status"]!="measured" or base["native_bilateral"] or
            not control["full_task"] or base["measured"]["ideal_lateral_allowance_m"]>=abs(base["measured"]["pre_ramp"]["intercept_m"][1]) or
            base["measured"]["ideal_lateral_allowance_m"]<=abs(base["optical_y_m"])):
        raise ValueError("Require independent measurement of first-stage centering error and a positive native control")
    registered = [r for r in offline["rows"] if "tree_10009" in r["run"]]
    if len(registered)!=3 or not all(z["cylinder"]["valid"] and abs(z["cylinder"]["offset_m"]-z["nominal_target_m"])<
            abs(z["surface_mean"]["offset_m"]-z["nominal_target_m"]) for r in registered for z in r["rows"]):
        raise ValueError("The frozen model did not improve the observed offline physical-centering error")
    signed = (observed["inputs"]|offline["inputs"]|fingerprints([previous/"roster.json",table,replay,
              Path(__file__),Path(cylinder.__file__)]))
    require_hashes(signed)
    out.mkdir(exist_ok=False,parents=True)
    protocols = []
    for parent in truth.cases(previous):
        p = read(parent/"protocol.json")
        j, = p["jobs"]
        old = Path(j["branch"])
        leaf = Path(f"tree_{j['tree']:03d}")/METHOD
        here = out/parent.name
        branch = here/old.name
        (branch/leaf).mkdir(parents=True)
        paths = old/"comparison.json",old/leaf/"cohort.json",old/leaf/"trial.json"
        c,h,t = map(read,paths)
        new = branch/"comparison.json",branch/leaf/"cohort.json",branch/leaf/"trial.json"
        locks = signed|p["inputs"]|fingerprints([parent/"protocol.json",*paths])
        save(new[0],c|dict(inputs=locks,cylinder_schema=SCHEMA))
        save(new[1],h)
        save(new[2],t|dict(inputs=t["inputs"]|locks|fingerprints(new[:2])))
        j = j|dict(branch=str(branch),inputs=fingerprints(new))
        protocol = here/"protocol.json"
        save(protocol,p|dict(inputs=locks,jobs=[j],cylinder_schema=SCHEMA,
             scope="Post-diagnostic physical same-site contact mechanism; optical estimation only; "
                   "unchanged action, displacement bound, deadline, two-pad rule and loaded exit."))
        protocols.append(protocol)
    save(out/"roster.json",dict(inputs=signed|fingerprints(protocols),cases=[str(x) for x in protocols],schema=truth.SCHEMA))


def audit(root,out):
    truth.report(root,out)
    all_cases = read(out/"contact_geometry.json")
    report = []
    signed = all_cases["inputs"]|fingerprints([out/"contact_geometry.json",Path(__file__)])
    for d in truth.cases(root):
        p = read(d/"audited/verified.json")
        row, = p["rows"]
        run = out_path(row["job"])
        filed = run/"whole_task/cylinder_center.jsonl"
        ev_path = run/"harvest.json"
        events = read(ev_path)["events"] if ev_path.is_file() else []
        if not filed.is_file():
            if unique(events,"paper_stem_pre_vla_observation"):
                raise ValueError("At-stem processing ran without the registered estimator journal")
            report.append(dict(id=d.name,history=[],full_task=row["full_task"],error=row.get("error")))
            continue
        known = unique(events,"paper_stem_temporal_anchors")
        t = Path(row["job"]["branch"])/f"tree_{row['job']['tree']:03d}"/METHOD/"trial.json"
        g = Path(read(t)["trials"][0]["guard"])
        c = Path(read(g)["centering"])
        fit = Path(read(c)["fit"])
        early,cutoff,late = cylinder.load_fit(fit)
        f,ctx = anchors(events,known["anchors"],early,cutoff)
        baseline = run.with_name(run.name+".terminal_head.jsonl")
        original = {}
        with baseline.open() as fp:
            for line in fp:
                t0 = json.loads(line)
                original[(t0["frame"],t0["stamp_ns"])] = t0["decision"]
        start,history = False,[]
        with filed.open() as fp:
            for line in fp:
                raw = json.loads(line)
                path = Path(raw["frame"])
                require_hashes({str(path):raw["sha256"]})
                if original[(str(path),raw["stamp"])]!=raw["original"] or raw["before"]!=start:
                    raise ValueError("Novel estimator must not overwrite the signed original test")
                sample, = cylinder.mapped([input_only(rgbd(path),None)],*late)
                result = cylinder.estimate(f,sample,raw["original"]) if raw["supported"] else raw["formed"]
                if raw["supported"] and ctx!=raw["supported"]:
                    raise ValueError("A different pair of measurements was used")
                applied,start,mode = select(raw["original"],result,start)
                for a,b in ((result,raw["formed"]),(applied,raw["decision"])):
                    if (a["valid"]!=b["valid"] or a.keys()!=b.keys() or
                            ("offset_m" in a and not np.isclose(a["offset_m"],b["offset_m"],rtol=0.,atol=3e-7))):
                        raise ValueError("The actual decision does not reproduce from the sealed raw frames")
                if mode!=raw["source"]:
                    raise ValueError("Different control authority used")
                history.append(raw)
                signed[str(path)]=raw["sha256"]
        signed |= fingerprints([ev_path,filed,baseline,fit])
        report.append(dict(id=d.name,history=history,full_task=row["full_task"],error=row.get("error")))
    require_hashes(signed)
    save(out/"cylinder_live.json",dict(rows=report,inputs=signed,schema=SCHEMA,scope="Measured known-case corrective test"))
    print(json.dumps([dict(id=q["id"],full=q["full_task"],error=q["error"],active=sum(
        r["source"]=="calibrated_cylinder" for r in q["history"])) for q in report]),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","replay","output"):
        parser.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    parser.add_argument("--job")
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.replay,a.root)
    elif a.command=="batch":
        mobile.__spec__ = __spec__
        for case in truth.cases(a.root):
            mobile.batch(case)
    elif a.command=="run":
        if ((os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1") or
                read(a.root/"protocol.json")["cylinder_schema"]!=SCHEMA):
            raise RuntimeError("Keeper of the original simulation-only isolated custody checks")
        with truth.install(),install():
            reserve.run(a.root,a.job)
    else:
        audit(a.root,a.output)
