"""Record safe teacher corrections from actual VLA decisions rejected by native checks."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import orchard_vla_recovery_capture as recovery
from .approach_capture import fingerprints, require_hashes
from .continuous_orchard_live import limits
from .joint_stations import read


TRAIN_SITE = "background_83"


def selection(run, spec, trigger="collision"):
    protocol, outcome = run/"protocol.json", run/"joint_state_trial.json"
    model, result = read(protocol), read(outcome)
    urdf = run/"scene"/"vehicle.urdf"
    if (model["site"] != spec["site"] or model["site"] != TRAIN_SITE or not model.get("checkpoint")
            or model.get("moveit_collision_mode") != "enforce" or result["stable_deposit"]
            or result["physically_broken"] or not np.allclose(model["park"],spec["park"],rtol=0.,atol=1.e-6)):
        raise ValueError("Require a real model-only, guarded, incomplete trial on the original training tree")
    require_hashes(model["inputs"] | result["inputs"])
    candidates = sorted(run.glob("chunk_????_candidates.json"))
    if len(candidates) < 4:
        raise ValueError("Too few actual model decisions to nominate corrections")
    selected = []
    pins = fingerprints([Path(__file__), protocol, outcome, urdf])
    lo, hi, _ = limits(urdf)
    for path in reversed(candidates):
        stem = path.name.removesuffix("_candidates.json")
        native_path = run/(stem+"_moveit_validity.json")
        audit, validity = read(path), read(native_path)
        if validity["mode"] != "enforce" or any(row["collision_veto_skipped"] for row in validity["invalid"]):
            raise ValueError("Collision enforcement was not preserved in the observed trial")
        if trigger == "collision":
            if not any(row["contact_pairs"] for row in validity["invalid"]):
                continue
        else:
            first = audit["batches"][0]
            failures = {row["candidate"] for row in audit["kinematic"]
                        if row.get("rejected", "").startswith("No bounded IK solution")}
            if first != {"begin": 0, "end": 8, "selected": None} or not set(range(8)) <= failures:
                continue
        packet = run/(stem+".npz")
        with np.load(packet,allow_pickle=False) as data:
            q, pose, stamp = data["joints"],data["measured"],int(data["sampled_ns"])
            if (q.shape != (8,) or pose.shape != (8,) or not np.isfinite(np.r_[q,pose]).all()
                    or stamp != audit["joint_observation"]["stamp_ns"] or data["observations"].shape != (2,3,256,256)):
                raise ValueError("Unexpected camera packet for this collision decision")
        if np.any(q[:6] < lo[:6]) or np.any(q[:6] > hi[:6]) or any(np.linalg.norm(q[:6]-r["joints"][:6]) < .085 for r in selected):
            continue
        region = "ascent" if pose[2] > .72 else "descent"
        selected.append(dict(raw=packet, trace=path, region=region, joints=q, tcp=pose, stamp=stamp,
                             native_trigger=trigger))
        pins |= fingerprints([path,native_path,packet])
        if len(selected) == 4:
            break
    if not selected:
        raise ValueError(f"No measured posture that actually preceded the registered {trigger} refusal")
    return selected,pins


def run(args):
    def observed(_,spec):
        return selection(args.source,spec,args.trigger)

    with patch.object(recovery,"packets",observed):
        recovery.run(args.reference,args.bench,args.fixed,args.source,args.source,args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference","bench","fixed","output","source"):
        p.add_argument("--"+name,type=lambda v:Path(v).resolve(),required=True)
    p.add_argument("--trigger", choices=("collision", "native_ik"), default="collision")
    run(p.parse_args())
