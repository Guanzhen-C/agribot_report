"""Locate a premature CLOSE preference on exact recorded real simulation inputs."""

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np

from task_vla_wire import Action, GripFeedback, encode_feedback
from . import native_orchard_phase_transfer as transfer, native_orchard_pregrasp_control as control
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-advance-input-cross-v166"
GROUPS = ("wrist_rgb","wrist_depth","mounted_rgb","arm_feedback")
ARM = len(GROUPS)-1


def shapley(outcomes, count):
    """Sum all exact within-pair replacements, including interactions."""
    n = math.factorial(count)
    expected = 1 << count
    if len(outcomes) != expected:
        raise ValueError("Measure the full crossed-input cube")
    return [sum((outcomes[mask | (1 << i)]-outcomes[mask])
                * math.factorial(k)*math.factorial(count-k-1)/n
                for mask in range(expected) if not mask & (1 << i)
                for k in [mask.bit_count()]) for i in range(count)]


def crossover(before,after,mask):
    early_views,early_state = before
    late_views,late_state = after
    return (np.stack([late_views[i] if mask & (1 << i) else early_views[i] for i in range(ARM)]),
            late_state if mask & (1 << ARM) else early_state)


def diagnostic(training, reference, frozen_replay, out):
    from vla_wire import connect_vla

    weight_file, teacher_file = training/"verified_phase_fit.json", reference/"verified_pregrasp_control.json"
    replay_file = frozen_replay/"verified_frozen_replay.json"
    cards, witness, shadows = map(read,(weight_file,teacher_file,replay_file))
    if (witness["schema"]!=control.SCHEMA or shadows["schema"]!=transfer.SCHEMA or
            not witness["control_physically_completed"]):
        raise ValueError("Use the successful original stationary stroke and independently frozen model replay")
    require_hashes(cards["inputs"] | witness["inputs"] | shadows["inputs"])
    archive = reference/"parked/whole_task/demonstration.npz"
    out.mkdir(parents=True,exist_ok=False)
    variants = {}
    for role,name in cards["variants"].items():
        encoded, grip = [],GripFeedback()
        with (np.load(archive,allow_pickle=False) as data,
              connect_vla(Path(name),out/(role+".log"),whole_task=True) as service):
            instruction = str(data["instruction"].item())
            for x,s,y in zip(data["views"],data["state"],data["actions"],strict=True):
                encoded.append(encode_feedback(s,x,grip,service.metadata["view_schema"]))
                grip.completed(Action(int(y)))
            a,b = [r["step"] for r in witness["measured"] if r["phase"] in ("pregrasp","at_stem")]
            if not (b==a+1 and (data["actions"][a],data["actions"][b])==(Action.ADVANCE,Action.CLOSE)):
                raise ValueError("Both original input arrays must come from a witnessed legal advance")
            rows = []
            for mask in range(1<<len(GROUPS)):
                image,state = crossover(encoded[a],encoded[b],mask)
                r = service.request(dict(views=base64.b64encode(image.tobytes()).decode("ascii"),
                                         state=state.tolist(),instruction=instruction))
                signed = r["scores"][Action.CLOSE]-r["scores"][Action.ADVANCE]
                rows.append(dict(mask=mask,after_streams=[g for i,g in enumerate(GROUPS) if mask&(1<<i)],
                                 action=Action(r["action"]).name,margin=r["margin"],close_minus_advance=signed,scores=r["scores"]))
        logged = shadows["replay"][role]["observations"]
        for i,original in ((0,logged[a]),(-1,logged[b])):
            if rows[i]["action"]!=original["action"] or not np.allclose(rows[i]["scores"],original["scores"],rtol=0,atol=.002):
                raise ValueError("Replacement study did not recover the two exact original endpoints")
        vectors = [r["close_minus_advance"] for r in rows]
        allocations = dict(zip(GROUPS,shapley(vectors,len(GROUPS)),strict=True))
        if abs(sum(allocations.values())-(vectors[-1]-vectors[0]))>1e-8:
            raise ValueError("Inconsistent within-pair allocations")
        variants[role] = dict(rows=rows,attribution=allocations,preference_shift=vectors[-1]-vectors[0],
                              before=vectors[0],after=vectors[-1])
        print(json.dumps(dict(role=role,close_minus_advance=[vectors[0],vectors[-1]],attribution=allocations)),flush=True)
    save(out/"verified_phase_cross.json",dict(schema=SCHEMA,results=variants,
         inputs=cards["inputs"] | witness["inputs"] | shadows["inputs"] |
                fingerprints([weight_file,teacher_file,replay_file,archive,Path(__file__)]),
         scope="Arithmetic sensitivity to replacing streams on one observed original pair. Mixed arrays are not "
               "physically synchronized inputs and are never sent to the controller or used for training or selection."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("training","reference","replay","output"):
        parser.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a = parser.parse_args()
    diagnostic(a.training,a.reference,a.replay,a.output)
