"""Execute one newly selected view in private Gazebo, with no contact authority."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import numpy as np

from . import orchard_oblique_views as runner
from . import orchard_same_pose_branch_probe as branch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_canonical_evidence_fit import SCHEMA as FIT, decision, forecast, prediction
from .orchard_canonical_observability import (
    MIN_RAYS, VIEWS, action_features, annotate, clean_stem_pixels, descriptor, read_camera, target_audit,
)
from .orchard_phase_gate import trigger
from .orchard_phase_probe import MAX_SIM_NS, MAX_WALL_NS
from .orchard_pose_conditioned_capture import MOTION_ERRORS, origin_at
from .orchard_pose_conditioned_evidence import context
from .orchard_same_pose_branch_evidence import observed_probe, shapes, validate_profile
from .stem_match_plan import pose_gap


SCHEMA = "live-canonical-view-selection-no-contact-v1"


def freeze(checkpoint,enrollment,out):
    model,q = read(checkpoint),read(enrollment)
    if model["schema"]!=FIT or read(Path(model["protocol"]))["split"]!=str(enrollment):
        raise ValueError("Require a calibrated model from the locked roster")
    proto = Path(q["acquire"])
    p = read(proto)
    signed = model["inputs"]|q["inputs"]|fingerprints([checkpoint,enrollment,proto,Path(__file__)])
    require_hashes(signed)
    jobs = [j|dict(contexts=[c|dict(order=list(VIEWS)) for c in j["contexts"]])
            for j in p["jobs"] if j["tree"] in q["partitions"]["test"]]
    if len(jobs)!=len(q["partitions"]["test"]):
        raise ValueError("All held-out trees must stay enrolled, even after a failed park")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",p|dict(schema=SCHEMA,model=str(checkpoint),inputs=signed,jobs=jobs,
         scope="Fresh Gazebo execution under both physical occlusions and a clear reference. Trigger is not an "
               "enrollment filter. The network can select one checked view only; no grasp or departure is enabled."))


def measure(arm,pick,policy,job,out,model):
    from agribot_hil_apple.harvest import pose
    from task_vla_rollout import quaternion, xyz
    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import matching_state, plan_duration

    contexts = [c|dict(order=[]) for c in job["contexts"]]
    canonical = np.r_[pick.target,pick.q]
    base_plan,event = arm.cartesian,arm.event
    wall_started = time.monotonic_ns()
    decisions, cached = [], []

    def clock():
        return arm.get_clock().now().nanoseconds

    def use_cached(start, goal):
        target = [*xyz(goal.position),*quaternion(goal.orientation)]
        if cached and max(pose_gap(target,cached[0][0]))<=1e-7 and matching_state(start,cached[0][1]):
            return cached.pop(0)[2]
        return base_plan(start,goal)

    def choose(action,margin):
        nonlocal wall_started
        used = {p.parent for p in decisions}
        raw, = [p for p in out.glob("context_*/initial.npz") if p.parent not in used]
        c = contexts[int(raw.parent.name.removeprefix("context_"))]
        frame = read_camera(raw)
        with np.load(raw,allow_pickle=False) as f:
            actual = f["tcp_in_base"]
        clock_start = clock()
        wall_started = time.monotonic_ns()
        initial = arm.state()
        reserve, trajectories, errors = {}, {}, {}
        cached.clear()
        origin = origin_at(canonical,c["advance_m"])
        for name,target in runner.destinations(origin).items():
            if clock()-clock_start>=MAX_SIM_NS or time.monotonic_ns()-wall_started>=MAX_WALL_NS:
                break
            try:
                outward = base_plan(initial,pose(target[:3],target[3:])) if name!="stay" else None
                mid = finish_state(outward,initial) if outward is not None else initial
                inward = base_plan(mid,pose(canonical[:3],canonical[3:]))
                legs = [(target,initial,outward)] if outward is not None else []
                trajectories[name] = [*legs,(canonical,mid,inward)]
                reserve[name] = runner.CAMERA_RESERVE_S+sum(plan_duration(p) for _,_,p in trajectories[name])
            except MOTION_ERRORS as error:
                errors[name] = str(error)
        options = action_features(frame,actual,canonical,reserve)
        planning_ns, planning_wall_ns = clock()-clock_start,time.monotonic_ns()-wall_started
        allowed = [a for a,s in reserve.items() if planning_ns+math.ceil(s*1e9)<=MAX_SIM_NS]
        values = forecast(model["models"]["x"],options,allowed) if planning_wall_ns<MAX_WALL_NS else {}
        selected = max(values,key=lambda a:(values[a],-VIEWS.index(a)),default=None)
        if selected is not None:
            c["order"].append(selected)
            cached.extend(trajectories[selected])
        receipt = raw.parent/"policy_before_execution.json"
        save(receipt,dict(selected=selected,plans=reserve,options=options,errors=errors,values=values,
                          native_trigger=trigger(action,margin),planning_ns=planning_ns,wall_ns=planning_wall_ns,
                          clock_start=clock_start,decided_ns=clock(),initial=fingerprints([raw])))
        decisions.append(receipt)
        return trigger(action,margin) or branch.PROBE

    def evaluate_after_return(kind,**values):
        event(kind,**values)
        if kind!="pose_conditioned_context":
            return
        folder = out/f"context_{values['index']:02d}"
        df = folder/"policy_before_execution.json"
        if not df.is_file():
            return
        p = read(df)
        r = read(folder/"record.json")
        q = r["choices"].get(p["selected"])
        evidence, elapsed, in_budget = None,None,False
        if q and q["eligible"]:
            x = descriptor([read_camera(v["path"]) for v in q["views"]],r["canonical"])
            evidence = float(prediction(model["models"]["canonical"],x["canonical"])[0])
            ns = clock()-r["first"]["wrist_ns"]
            elapsed = ns*1e-9
            in_budget = ns<=MAX_SIM_NS and time.monotonic_ns()-wall_started<=MAX_WALL_NS
        post = folder/"policy_after_return.json"
        save(post,dict(readout=evidence,time_s=elapsed,within_budget=in_budget,at_ns=clock(),
                       wall_ns=time.monotonic_ns()-wall_started,
                       optical_allow=in_budget and decision(evidence,model["thresholds"]["canonical"])))
        return_receipts.append(post)

    previous = branch.probe_reason
    return_receipts = []
    arm.cartesian,arm.event,branch.probe_reason = use_cached,evaluate_after_return,choose
    try:
        return branch.probe(arm,pick,policy,job|dict(contexts=contexts),out)|fingerprints(decisions+return_receipts)
    finally:
        arm.cartesian,arm.event,branch.probe_reason = base_plan,event,previous


@contextmanager
def install(root):
    p = read(root/"protocol.json")
    require_hashes(p["inputs"])
    model = read(Path(p["model"]))
    with branch.install():
        runner.SCHEMA,runner.__spec__ = SCHEMA,__spec__
        runner.measure = lambda arm,pick,policy,job,out: measure(arm,pick,policy,job,out,model)
        yield


def audit(root,out):
    protocol = root/"protocol.json"
    cfg = read(protocol)
    signed = cfg["inputs"]|fingerprints([protocol])
    require_hashes(signed)
    model = read(Path(cfg["model"]))
    rows, jobs = [], []
    for job in cfg["jobs"]:
        ident = job["id"]
        folder = root/ident
        attempt = root/"attempts"/(ident+".json")
        a = read(attempt)
        if a["job"]!=job:
            raise ValueError("Changed live enrollment")
        require_hashes(a["inputs"])
        signed |= a["inputs"]|fingerprints([attempt])
        if (folder/"summary.json").is_file():
            meta = read(folder/"summary.json")
            if meta["native"]["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]] or meta["physical_can"]:
                raise ValueError("Runtime profile replaced the original action model or enabled CAN")
        h = read(folder/"harvest.json")
        mission = read(folder/"scene/rdk/mission.json")
        if (mission["can_required_for_motion"] or mission["hpm6750_enabled"] or
                mission["paper_target_site"]!=job["site"] or h["harvested"] or
                any(e["event"] in {"task_action_executed","stem_contacts_confirmed","stem_detached_from_tree"}
                    for e in h["events"])):
            raise ValueError("The optical study must never send CAN, close jaws, or drive")
        shapes(folder/"scene/world.sdf")
        geom = folder/"measured_geometry.json"
        if geom.is_file():
            signed |= fingerprints([geom])
        records, current = {}, []
        for fp in map(Path,a["records"]):
            if fp.parents[1]!=folder:
                raise ValueError("A live observation crossed tree boundaries")
            original = read(fp)
            c = original["context"]
            planned = job["contexts"][c["index"]]
            if any(c[k]!=planned[k] for k in ("index","profile","advance_m")) or len(c["order"])>1:
                raise ValueError("Mutated fixture or executed multiple selected views")
            with observed_probe():
                row = context(fp,job|dict(contexts=[c]),h["events"],signed)
            records[c["index"]] = row
            if "initial" not in row:
                continue
            validate_profile(row|dict(profile=c["profile"]),read(geom),h["events"])
            when = fp.parent/"policy_before_execution.json"
            p = read(when)
            if signed[str(when)]!=fingerprints([when])[str(when)] or p["initial"]!={row["initial"]["path"]:row["initial"]["sha256"]}:
                raise ValueError("The selector did not commit against the first real image")
            raw = row["initial"]["path"]
            with np.load(raw,allow_pickle=False) as f:
                tcp = f["tcp_in_base"]
            options = action_features(read_camera(raw),tcp,original["canonical"],p["plans"])
            allowed = [v for v,s in p["plans"].items() if p["planning_ns"]+math.ceil(s*1e9)<=MAX_SIM_NS]
            values = forecast(model["models"]["x"],options,allowed) if p["wall_ns"]<MAX_WALL_NS else {}
            name = max(values,key=lambda v:(values[v],-VIEWS.index(v)),default=None)
            if name!=p["selected"] or c["order"]!=([name] if name is not None else []) or (
                    name in original["choices"] and original["choices"][name]["begin_ns"]<p["decided_ns"]):
                raise ValueError("Future images or action outcomes affected the committed selection")
            observation = row["options"].get(name)
            evidence = None
            if observation:
                x = descriptor([read_camera(v["path"]) for v in observation["views"]],original["canonical"])
                evidence = float(prediction(model["models"]["canonical"],x["canonical"])[0])
            after = fp.parent/"policy_after_return.json"
            proof = read(after)
            if signed[str(after)]!=fingerprints([after])[str(after)] or proof["readout"]!=evidence or (
                    observation and proof["at_ns"]<original["choices"][name]["end_ns"]) or (
                    proof["within_budget"] and (proof["at_ns"]-row["first"]["wrist_ns"]>MAX_SIM_NS+10_000_000 or
                                                proof["wall_ns"]>MAX_WALL_NS+10_000_000)) or (
                    proof["optical_allow"]!=(proof["within_budget"] and decision(evidence,model["thresholds"]["canonical"]))):
                raise ValueError("The live readout was not computed on the measured returned action")
            current.append((row,original,observation,dict(tree=job["tree"],profile=c["profile"],selected=name,
                 executed=bool(observation),readout=evidence,within_budget=proof["within_budget"],
                 total_camera_to_return_s=proof["time_s"],optical_allow=proof["optical_allow"],
                 original_approval=None if not observation else observation["accepted"],
                 native_trigger=p["native_trigger"],record=str(fp))))
        ref = next((r for r,_,_,z in current if z["profile"]=="clear"),None)
        if ref is not None:
            clear = read_camera(ref["initial"]["path"])
            points = np.asarray(read(geom)["stem_points"])
            clean = clean_stem_pixels(clear,points)
        for r,raw,observation,z in current:
            z["reference_label"] = None
            if ref is not None and observation and len(clean[0])>=MIN_RAYS:
                first = read_camera(r["initial"]["path"])
                pos,ang = pose_gap(first[1],clear[1])
                if pos<=.001 and ang<=.008:
                    hidden = target_audit(clear,first,points)
                    actual = [read_camera(v["path"]) for v in observation["views"]]
                    z["reference_label"] = annotate(actual,clear,clean,hidden,raw["canonical"])
            rows.append(z)
        jobs.append(dict(tree=job["tree"],exit=a["exit_code"],records=len(records),
                         missing=sum(i not in records or "initial" not in records[i] for i in range(len(job["contexts"])))))
    save(out,dict(schema=SCHEMA,inputs=signed,rows=rows,jobs=jobs,scope=cfg["scope"]))
    print(json.dumps(dict(jobs=jobs,rows=rows)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","run","batch","audit"))
    p.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--enrollment",type=lambda s:Path(s).resolve())
    p.add_argument("--checkpoint",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    p.add_argument("--output",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.checkpoint,a.enrollment,a.root)
    elif a.command=="audit":
        audit(a.root,a.output)
    else:
        with install(a.root):
            runner.batch(a.root) if a.command=="batch" else runner.run(a.root,a.job)
