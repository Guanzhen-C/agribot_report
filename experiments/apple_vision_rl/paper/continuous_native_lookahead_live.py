"""Use the tail of unchanged VLA samples to avoid committing to short dead ends."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_joint_observation import MODES
from ..parked_scene import FINGERS, JOINTS
from . import continuous_feasible_ensemble as ensemble, continuous_orchard_live as live
from . import continuous_retimed_live as retimed, continuous_sim_collision_probe as diagnostics
from .approach_capture import fingerprints
from .joint_stations import read, save


SHADOW_LIMIT = 3
MIN_ADDITIONAL_STEPS = 2
OPEN_GAP_M = .014
BEGIN_CLOSURE_M = .001


def may_compare_future(gap, actions):
    # Forecasting from an unchanged collision scene is not valid after the jaw takes hold.
    return gap >= OPEN_GAP_M and float(actions[:6, 6].min()) >= gap-BEGIN_CLOSURE_M


def select(chunks, gap, compile_head, compile_tail):
    support, kinematic, native, shadows = [], [], [], []
    for index, actions in enumerate(chunks):
        try:
            compiled = compile_head(actions, False)
        except (ValueError, RuntimeError) as error:
            kinematic.append(dict(candidate=index, rejected=str(error)))
            continue
        supported = len(compiled.segments)
        support.append((index,supported))
        kinematic.append(dict(candidate=index, timed_segments=supported))

    incumbent = None
    for index in ensemble.candidate_order(chunks,support):
        actions = chunks[index]
        try:
            head = compile_head(actions, True)
        except (ValueError, RuntimeError) as error:
            native.append(dict(candidate=index,rejected=str(error)))
            continue
        n = len(head.segments)
        native.append(dict(candidate=index,collision_checked_segments=n))
        if incumbent is None:
            incumbent = index
            if not may_compare_future(gap,actions):
                break
        shadow = dict(candidate=index,real_prefix_segments=n)
        if may_compare_future(gap,actions):
            try:
                following = compile_tail(actions[n:],head)
            except (ValueError, RuntimeError) as error:
                shadow.update(rejected=str(error),future_segments=0)
            else:
                shadow.update(future_segments=len(following.segments),last_refusal=following.skipped)
            shadows.append(shadow)
            if shadow["future_segments"] >= MIN_ADDITIONAL_STEPS:
                return index, dict(kinematic=kinematic,collision=native,lookahead=shadows,baseline=incumbent)
        if len(shadows) >= SHADOW_LIMIT:
            break
    return incumbent, dict(kinematic=kinematic,collision=native,lookahead=shadows,baseline=incumbent)


def lookahead_run(args):
    dispatch, emit = live.dispatch, live.save

    def sampled(arm, plant, predict, bounds, previous, record):
        from moveit_msgs.srv import GetStateValidity

        def choose(views, anchor, instruction):
            now = arm.get_clock().now().nanoseconds
            q = np.array([arm.joints[n] for n in JOINTS+FINGERS])
            chunks = np.stack([predict(views,anchor,instruction) for _ in range(ensemble.CANDIDATES)])

            def collision_free(row):
                request = GetStateValidity.Request(robot_state=arm.state(row),group_name="arm")
                return arm.call("/check_state_validity",GetStateValidity,request,timeout=3.).valid

            def solve(p, rotation, seed):
                return plant.solve(p,Rotation.from_quat(rotation),seed)

            def head(actions, native):
                return ensemble.compile_timed_prefix(anchor,actions,now,now,q,*bounds,solve,
                    collision_free if native else lambda _: True,plant.pose)

            def shadow(tail, path):
                future_anchor = np.asarray(path.segments[-1]["goal"])
                return ensemble.compile_timed_prefix(future_anchor,tail,now,now,path.samples[-1],
                    *bounds,solve,collision_free,plant.pose)

            index, details = select(chunks,anchor[7],head,shadow)
            emit(record.with_name(record.stem+"_candidates.json"),
                dict(selected=index,count=len(chunks),actions_before_dispatch=chunks.tolist(),**details))
            if index is None:
                raise RuntimeError("No unchanged VLA candidate passes the native timing and collision checks")
            return chunks[index]

        return dispatch(arm,plant,choose,bounds,previous,record)

    def registered(path, doc):
        if path.name == "protocol.json":
            doc |= dict(inputs=doc["inputs"] | fingerprints([Path(__file__),Path(ensemble.__file__)]),
                candidate_count=ensemble.CANDIDATES, native_shadow_limit=SHADOW_LIMIT,
                candidate_selection="Native feasibility of the unchanged sampled tail ranks candidates only; "
                    "the normal dispatcher checks and executes only a short prefix from real feedback.")
        return emit(path,doc)

    with patch.object(live,"dispatch",sampled), patch.object(live,"save",registered):
        retimed.run(args)


def run(args):
    args.collision_mode = diagnostics.ENFORCE
    with patch.object(ensemble,"run",lookahead_run):
        diagnostics.run(args)
    outcome = args.output/"joint_state_trial.json"
    candidates = sorted(args.output.glob("chunk_????_candidates.json"))
    reports = sorted(args.output.glob("chunk_????_moveit_validity.json"))
    observed = [row for p in reports for row in read(p)["invalid"]]
    if any(r["collision_veto_skipped"] for r in observed):
        raise RuntimeError("Collision enforcement must remain active in this trial")
    docs = [read(p) for p in candidates]
    counts = Counter(s.get("rejected", "shadow_admitted") for d in docs for s in d["lookahead"])
    save(args.output/"native_lookahead_audit.json",dict(lookahead_changes=sum(d["selected"]!=d["baseline"] for d in docs),
        decisions=len(docs), shadow_checks=dict(counts),
        inputs=fingerprints([outcome,*candidates,*reports])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
