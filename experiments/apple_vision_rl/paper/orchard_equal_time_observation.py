"""Contrast a checked forward view with an equal-time stationary wrist retake."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import orchard_risk_holdout as holdout, orchard_risk_observation as risk
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session
from .stem_match_plan import pose_gap


SCHEMA = "counterbalanced-equal-time-observation-v155"
SHARED = holdout.D
BANK = SHARED.PAIR.bank
ROLES = ("stationary", "forward")
ORDER = (("t53009_004", "stationary"), ("t63007_000", "forward"), ("t63008_001", "stationary"),
         ("t63008_001", "forward"), ("t63007_000", "stationary"), ("t53009_004", "forward"))
SHORT_M = holdout.SHORT
STEP_M = BANK.MID_M - SHORT_M
DELAY_NS = 2_050_000_000
LATE_NS = 210_000_000
PAIR_TIME_NS = 140_000_000
PLAN_NS = 1_450_000_000
PAIR_OFFSET_MM = .025
REG = .0025


def apply_calibration(probability, model):
    if probability is None:
        return None
    return float(expit(model["slope"]*logit(np.clip(probability, 1e-5, 1.-1e-5))+model["bias"]))


def fit_development(rows):
    valid = [r for r in rows if r["status"] == "usable" and r["initial_probability"] is not None]
    trees = Counter(r["tree"] for r in valid)
    if len(trees) < 3 or {r["contact"] for r in valid} != {False, True} or len({r["key"] for r in valid}) != len(valid):
        raise ValueError("Recalibration needs both independent pad labels and distinct development trees")
    x = logit(np.clip([r["initial_probability"] for r in valid], 1e-5, 1.-1e-5))
    y = np.array([r["contact"] for r in valid], dtype=float)
    w = np.array([1./(len(trees)*trees[r["tree"]]) for r in valid])

    def objective(theta):
        slope, bias = theta
        z = slope*x+bias
        penalty = REG*((slope-1.)**2+bias**2)
        err = (expit(z)-y)*w
        return float(w @ (np.logaddexp(0.,z)-y*z)+penalty), np.array([
            err @ x + 2.*REG*(slope-1.), err.sum()+2.*REG*bias])

    result = minimize(objective, (1.,0.), jac=True, method="L-BFGS-B", bounds=((.05, 8.), (-5.,5.)))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"The preregistered monotone calibration did not converge: {result.message}")
    score = expit(result.x[0]*x+result.x[1])
    return dict(slope=float(result.x[0]), bias=float(result.x[1]), trees=sorted(trees), n=len(valid),
                before_brier=float(w @ (expit(x)-y)**2), after_brier=float(w @ (score-y)**2),
                inputs="V153 tree-held-out first-view score and actual contact label only",
                scope="Fitting data scores are descriptive; no nested calibration or policy decision estimate.")


def freeze(source, root):
    original = source / "protocol.json"
    terminal = source / "verified_holdout.json"
    prior, proof = holdout.verify(source), read(terminal)
    checkpoint = Path(prior["policy_root"])
    dev = checkpoint / "verified_development.json"
    train = read(dev)
    if (proof["schema"] != holdout.SCHEMA or proof["statistics"]["assigned"] != 16 or
            train["schema"] != risk.SCHEMA or proof["inputs"].get(str(original)) != fingerprints([original])[str(original)]):
        raise ValueError("Use the complete stationary outcome and originally signed pre-application plans")
    risk.load_bundle(checkpoint)
    cal = fit_development(train["rows"])
    if set(cal["trees"]) - set(train["training_trees"]):
        raise ValueError("A non-development tree entered calibration")
    jobs = []
    for park, role in ORDER:
        job, = [r for r in prior["jobs"] if r["park_id"] == park]
        measured = [r for r in proof["rows"] if r["tree"] == job["tree"] and r["status"] == "usable"]
        if (job["tree"] in cal["trees"] or len(measured) != 4 or {r["contact"] for r in measured} != {False, True}):
            raise ValueError("This controlled contrast requires a previously qualified fixed-action reference, not unseen-tree efficacy")
        jobs.append(job | dict(id=job["id"]+"_"+role, role=role, probes=[q | dict(role=role) for q in job["probes"]]))
    direct = prior["inputs"] | fingerprints([original, terminal, dev, Path(__file__),
             Path(SHARED.__file__), Path(SHARED.PAIR.__file__), Path(BANK.__file__)])
    require_hashes(direct)
    root.mkdir(exist_ok=False, parents=True)
    plan = root / "protocol.json"
    save(plan, dict(schema=BANK.SCHEMA, study=SCHEMA, inputs=direct, jobs=jobs, groups=dict(test=sorted({r["tree"] for r in jobs})),
         calibration=cal, chain=prior["chain"], optics=prior["optics"], policy_root=str(checkpoint), source=str(source),
         timing=[DELAY_NS, LATE_NS, PAIR_TIME_NS, PLAN_NS], max_offset_gap_mm=PAIR_OFFSET_MM,
         close_cutoff=risk.CUTOFF, primary="actual_same_pose_retake_vs_forward_at_matched_time_and_equivalent_contact",
         scope="New fixed exposures and independently actuated pad outcomes on previously exposed parks, excluded from "
               "model fitting. Same initial geometry check. Neither observation score actuates the robot."))
    save(root / "seal.json", dict(schema=SCHEMA, inputs=fingerprints([plan])))
    print(json.dumps(dict(study=SCHEMA, jobs=[r["id"] for r in jobs], calibration=cal)), flush=True)


def verify(root):
    seal, plan = (read(root / n) for n in ("seal.json", "protocol.json"))
    if (seal["schema"] != SCHEMA or plan["study"] != SCHEMA or
            [(r["park_id"],r["role"]) for r in plan["jobs"]] != list(ORDER) or
            plan["timing"] != [DELAY_NS, LATE_NS, PAIR_TIME_NS, PLAN_NS] or plan["close_cutoff"] != risk.CUTOFF):
        raise ValueError("Observation slot or matched role modified after registration")
    require_hashes(seal["inputs"] | plan["inputs"])
    return plan


def valid_delay(elapsed):
    return DELAY_NS <= elapsed <= DELAY_NS+LATE_NS


def worker(plan, job_id, out):
    from agribot_hil_apple.harvest import pose
    from . import contact_trial, stem_transport_trial

    job, = [j for j in plan["jobs"] if j["id"] == job_id]
    role = job["role"]
    move, capture = contact_trial.move, stem_transport_trial.capture
    pending = None

    def substitute_move(arm, destination, q):
        if (pending is None or pending["checked"] is not None or
                not np.array_equal(np.asarray(destination), pending["long"])):
            return move(arm,destination,q)
        path = arm.cartesian(arm.state(), pose(destination,q))
        if len(path.points) < 2:
            raise RuntimeError("Both observation roles require an independently checked optional Cartesian path")
        end = path.points[-1].time_from_start
        duration = end.sec*1_000_000_000 + end.nanosec
        if not 0 < duration <= PLAN_NS:
            raise RuntimeError("The checked optional path cannot fit the preregistered time slot")
        check_ns = arm.get_clock().now().nanoseconds
        pending["checked"] = dict(planned_ns=duration, checked_ns=check_ns, dispatched=role == "forward")
        if role == "forward":
            arm.execute(path)

    def acquire(pick, fixture, folder, stage, dest, live, previous):
        nonlocal pending
        if stage == "early":
            pending = None
            early = capture(pick,fixture,folder,stage,dest,live,previous)
            short, long = (dest + d*pick.direction for d in (SHORT_M, BANK.MID_M))
            move(pick.arm, short, pick.q)
            same = capture(pick,fixture,folder,"short_middle",short,live,early["observation"]["matched_ns"])
            pending = dict(short=same, short_goal=short, long=long, checked=None, folder=folder)
            return early | dict(short_middle=same)
        if stage != "middle":
            return capture(pick,fixture,folder,stage,dest,live,previous)
        if pending is None or pending["checked"] is None or pending["folder"] != folder:
            raise RuntimeError("Missing checked branch at the original pre-close acquisition")
        first, overview = pending["short"]["observation"]["matched_ns"]
        goal = dest if role == "forward" else pending["short_goal"]
        extra = capture(pick,fixture,folder,stage,goal,live,(first+DELAY_NS-1,overview))
        delta = extra["observation"]["matched_ns"][0]-first
        if not valid_delay(delta):
            raise RuntimeError("The fresh image missed the matched observation slot")
        return extra | dict(timing=pending["checked"] | dict(role=role, first_ns=first, measured_ns=delta))

    def exact(_):
        return acquire

    with (patch.object(contact_trial, "move", substitute_move), patch.object(SHARED.PAIR, "with_short", exact),
          patch.object(SHARED.CROSS, "RADII_MM", holdout.RADII)):
        SHARED.CROSS.worker(plan,job_id,out)


def individual_witness(short_receipt, raw, camera, commands):
    checked = SHARED.PAIR.truth.causal(short_receipt, raw["command_ns"])
    early, middle, terminal = camera
    timing = raw["frames"]["middle"]["timing"]
    role = raw["role"]
    delta = middle["stamp"]-checked["stamp"]
    if (role not in ROLES or short_receipt != raw["frames"]["early"]["short_middle"]["observation"] or
            timing["role"] != role or timing["measured_ns"] != delta or not valid_delay(delta) or
            timing["first_ns"] != checked["stamp"] or not 0 < timing["planned_ns"] <= PLAN_NS or
            not early["stamp"] < checked["stamp"] <= timing["checked_ns"] < middle["stamp"] < terminal["stamp"] or
            timing["dispatched"] != (role == "forward")):
        raise ValueError("The original synchronized exposure is outside the registered checked time slot")
    active = [r for r in commands if checked["stamp"] <= r["sim_time_ns"] < middle["stamp"]]
    if len(active) != (1 if role == "forward" else 0) or any(len(r["joint_names"]) != 6 for r in active):
        raise ValueError("Observed arm command history is inconsistent with the assigned option")
    near_span, _ = pose_gap(early["tcp"],checked["tcp"])
    span, angle = pose_gap(checked["tcp"],middle["tcp"])
    expected = STEP_M if role == "forward" else 0.
    if (abs(near_span-SHORT_M) > .0015 or abs(span-expected) > .0015 or angle > .012 or
            pose_gap(checked["base"],middle["base"])[0] > .004):
        raise ValueError("Measured endpoint did not stay at the same pose or follow the checked forward displacement")
    if role == "forward":
        short_axis = np.subtract(checked["tcp"][:3],early["tcp"][:3])/near_span
        actual = np.subtract(middle["tcp"][:3],checked["tcp"][:3])
        if np.linalg.norm(actual-STEP_M*short_axis) > .0015:
            raise ValueError("Equal path length in the wrong direction is not a checked forward view")
    fruit = raw["frames"]["early"]["short_middle"]["fruit_in_world"]
    end = raw["frames"]["middle"]["fruit_in_world"]
    if any(actual > bound for actual,bound in zip(pose_gap(fruit,end),(.0007,.009),strict=True)):
        raise ValueError("The parked stem moved during the observation comparison")
    return checked, near_span, span, dict(first=checked, latest=middle, elapsed_ns=delta, travel_m=span,
                                       terminal=terminal, planned_ns=timing["planned_ns"], target_pose=fruit)


def pair_checks(left, right):
    if left["status"] != "usable" or right["status"] != "usable":
        return dict(admitted=False, cause="unavailable")
    a, b = left["witness"], right["witness"]
    tcp, angle = pose_gap(a["first"]["tcp"],b["first"]["tcp"])
    base, yaw = pose_gap(a["first"]["base"],b["first"]["base"])
    target, target_angle = pose_gap(a["target_pose"],b["target_pose"])
    difference_ns = abs(a["elapsed_ns"]-b["elapsed_ns"])
    gap = abs(left["physical_mm"]-right["physical_mm"])
    flags = dict(time=difference_ns<=PAIR_TIME_NS, wrist=tcp<=.0015 and angle<=.012,
                 base=base<=.004 and yaw<=.012, same_target=target<=.0007 and target_angle<=.009,
                 same_contact=gap<=PAIR_OFFSET_MM and left["contact"] == right["contact"])
    return dict(admitted=all(flags.values()), tests=flags, time_gap_s=difference_ns*1e-9, wrist_gap_m=tcp,
                wrist_angle_rad=angle, base_gap_m=base, base_angle_rad=yaw, target_gap_m=target,
                target_angle_rad=target_angle, signed_contact_gap_mm=gap)


def diagnostics(rows):
    available = [r for r in rows if r["status"] == "usable"]
    result = {}
    for mode in ("short_raw", "short_calibrated", "optional_calibrated"):
        groups = defaultdict(list)
        for r in available:
            p = r["scores"][mode]
            decision = risk.approved(p)
            penalty = risk.loss(decision,r["contact"])
            t = r["witness"]["elapsed_ns"]*1e-9 if mode == "optional_calibrated" else 0.
            groups[r["tree"]].append((decision,r["contact"],penalty + risk.prior.PRICE_PER_SIM_S*t))
        all_ = [rec for group in groups.values() for rec in group]
        result[mode] = dict(count=len(all_), false_close=sum(d and not y for d,y,_ in all_),
                            missed_close=sum(not d and y for d,y,_ in all_),
                            macro_cost=mean(mean(x[2] for x in group) for group in groups.values()) if groups else None)
    return result


def audit(root, plan):
    if not all((root / "attempts" / (j["id"]+".json")).is_file() for j in plan["jobs"]):
        raise ValueError("Run or retain every originally assigned job before scoring")
    physics = root / "verified_physics.json"
    SHARED.PAIR.truth.audit(root,physics)
    signed = plan["inputs"] | fingerprints([physics, Path(__file__)])
    by_short, logs = {}, {}

    def check_short(short, raw, camera):
        cmd = Path(short["path"]).parents[1] / "arm_commands.jsonl"
        if cmd not in logs:
            with cmd.open() as file:
                logs[cmd] = [json.loads(line) for line in file]
        first, a, b, witness = individual_witness(short,raw,camera,logs[cmd])
        by_short[short["path"]] = witness
        return first,a,b

    optics = risk.F.archive.load_fit(Path(plan["optics"]))
    model = risk.load_bundle(Path(plan["policy_root"]))
    with patch.object(SHARED.PAIR, "check_short", check_short):
        decoded = list(risk.acquire_extension(root,plan,optics,signed))
    jobs = {j["id"]:j for j in plan["jobs"]}
    rows, mapping = [], {}
    for item in decoded:
        job, index = item["key"].rsplit(":",1)
        j = jobs[job]
        r = {k:v for k,v in item.items() if k != "profiles"} | dict(role=j["role"], park=j["park_id"], index=int(index))
        if item["status"] == "usable":
            c = risk.prior.probability(item["profiles"]["short"],model["calibration"])
            n = risk.prior.probability(item["profiles"]["long"],model["calibration"])
            r.update(witness=by_short[r["input_frames"][1]],
                     scores=dict(short_raw=c, optional_raw=n, short_calibrated=apply_calibration(c,plan["calibration"]),
                                 optional_calibrated=apply_calibration(n,plan["calibration"])))
        rows.append(r)
        mapping[r["park"],r["index"],r["role"]] = r
    pairs = []
    for park,index in sorted({(r["park"],r["index"]) for r in rows}):
        a,b = (mapping[park,index,m] for m in ROLES)
        w = pair_checks(a,b)
        pairs.append(dict(park=park, index=index, witness=w, roles=[a["key"],b["key"]], contact=a["contact"] if w["admitted"] else None))
    accepted = {k for p in pairs if p["witness"]["admitted"] for k in p["roles"]}
    require_hashes(signed)
    stats = {m:diagnostics([r for r in rows if r["role"] == m and r["key"] in accepted]) for m in ROLES}
    save(root / "verified_equal_time.json", dict(schema=SCHEMA, inputs=signed, rows=rows, pairs=pairs,
         registered=len(rows), measured=Counter(r["status"] for r in rows), matched=len(accepted)//2, matched_costs=stats,
         all_measured_costs={m:diagnostics([r for r in rows if r["role"] == m]) for m in ROLES},
         scope="Separate actual close actions at previously qualified parks. Pair matching and early exclusions are explicit. "
               "No whole mobile task, control-policy success or causal effect on unmatched pairs is inferred."))
    print(json.dumps(dict(registered=len(rows), matched=len(accepted)//2, stats=stats)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "source", "output"):
        p.add_argument("--"+k, type=lambda s: Path(s).resolve(), required=k == "root")
    p.add_argument("--job")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    with sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.source, a.root)
        else:
            BANK.isolated()
            config = verify(a.root)
            if a.mode == "record":
                with patch.object(BANK, "__spec__", __spec__):
                    BANK.record(a.root,config,a.limit if a.limit is not None else len(config["jobs"]))
            elif a.mode == "worker":
                worker(config,a.job,a.output)
            else:
                audit(a.root,config)
