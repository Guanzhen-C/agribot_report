"""Verify that every executed pose was an exact prefix of a sampled VLA action."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M, integrate
from ..continuous_time_scaling import MAX_PREFIX_NS
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def audit(root):
    protocol, outcome = root/"protocol.json", root/"joint_state_trial.json"
    spec, result = read(protocol), read(outcome)
    if spec.get("moveit_collision_mode", "enforce") != "enforce":
        raise ValueError("This proof requires enforced native collision checks")
    require_hashes(result["inputs"] | spec["inputs"])
    paths = sorted(root.glob("chunk_????_candidates.json"))
    requests = sorted(root.glob("raw_prediction_*.json"))
    evidence = [protocol,outcome,*paths,*requests]
    count, issued, completed, overrides = 0,0,0,0
    for path in paths:
        candidate = read(path)
        number, selected = candidate["count"], candidate["selected"]
        observed = candidate["joint_observation"]
        if observed["wire_requests"] != number:
            raise ValueError("Candidate count differs from the observed model queries")
        if [f.name for f in requests[count:count+number]] != [
            f"raw_prediction_{i:04d}.json" for i in range(count,count+number)
        ]:
            raise ValueError("Missing emitted native action chunks")
        samples = np.asarray(candidate["actions_before_dispatch"])
        if samples.shape != (number, HORIZON, 7):
            raise ValueError("Unexpected candidate tensor shape")
        for sample, emitted in zip(samples, requests[count:count+number], strict=True):
            row = read(emitted)
            exact = np.asarray(row["raw_actions"])
            exact[:, 6] = np.clip(exact[:, 6],0.,MAX_GAP_M)
            if not (np.array_equal(exact,sample) and np.array_equal(exact,row["proposed_after_jaw_limit"])):
                raise ValueError("Action xyz or rotation differs from the model sample")
        count += number
        stem = path.name.removesuffix("_candidates.json")
        command_path, observation = root/(stem+".json"), root/(stem+".npz")
        evidence.extend([command_path,observation])
        dispatched = read(command_path)
        if not dispatched.get("issued"):
            continue
        if type(selected) is not int or not 0 <= selected < len(samples) or not np.array_equal(samples[selected],dispatched["actions"]):
            raise ValueError("An executed command was not exactly one of the native candidates")
        if not any(r["candidate"]==selected and r.get("collision_checked_segments",0)>0 for r in candidate["collision"]):
            raise ValueError("An executed candidate lacks independent collision acceptance")
        duration, segments = dispatched["execution"]["duration_sim_sec"], dispatched["execution"]["segments"]
        if not 0 < duration <= MAX_PREFIX_NS / 1.e9 + 1.e-8 or not 0 < len(segments) <= EXECUTE_STEPS:
            raise ValueError("A forecast was executed beyond the real prefix time horizon")
        with np.load(observation, allow_pickle=False) as observation_data:
            if int(observation_data["sampled_ns"]) != observed["stamp_ns"]:
                raise ValueError("The actual dispatched prediction used another observation")
            exact = integrate(observation_data["measured"], samples[selected,:len(segments)])
        goals = np.array([s["goal"] for s in segments])
        if not (np.allclose(exact[:,[0,1,2,7]],goals[:,[0,1,2,7]],atol=1.e-10,rtol=0.)
                and np.allclose(np.abs(np.sum(exact[:,3:7]*goals[:,3:7],axis=1)),1.,atol=1.e-9,rtol=0.)):
            raise ValueError("The executed end poses were modified after candidate selection")
        issued += 1
        completed += int(dispatched.get("finished") is True)
        overrides += int("baseline" in candidate and selected != candidate["baseline"])
    if count != len(requests) or count != result["candidate_count"] or not completed <= result["action_chunks_issued"] <= issued:
        raise ValueError("Logged commands do not reconcile with the independent run receipt")
    return dict(site=result["site"],requests=count,issued=issued,finished=completed,lookahead_changes_issued=overrides,
        physically_gripped=result["physically_gripped"], physically_broken=result["physically_broken"],
        stable_deposit=result["stable_deposit"], closed_loop_complete=result["closed_loop_complete"],
        scope="Audits action provenance; does not turn a failed harvest into a pass.",inputs=fingerprints(evidence))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--output", type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    checks = audit(a.run)
    save(a.output, checks)
    print(json.dumps({k: v for k,v in checks.items() if k!="inputs"}, allow_nan=False), flush=True)
