"""Replay an exact crossed input comparison at the same physical closing approach."""

import argparse
import base64
import itertools
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA, STATE_DIMS, VIEW_SHAPE
from vla_wire import connect_vla
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read, save
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


FACTORS = ("wrist", "overview", "kinematics", "grip")
BITS = tuple(itertools.product((0,1),repeat=len(FACTORS)))


def read_input(root, role, digests):
    folder = root/role
    events = read(folder/"harvest.json")["events"]
    close = unique(events,"task_policy_step",action="CLOSE",guard_state="at_stem")
    admission = unique(events,"native_scout_admission")
    terminals = [event for event in events if event["event"]=="native_anchor_gate" and event["passed"]]
    if not (close and terminals and admission and len(admission["admitted"])==2):
        raise ValueError("Matched replay requires a measured successful view route and native closing decision")
    raw = folder/"whole_task/raw"/"step_02.npz"
    model = folder/close["model_input"]
    for path in (model,raw):
        digests[str(path)] = file_hash(path)
    with np.load(model,allow_pickle=False) as a, np.load(raw,allow_pickle=False) as evidence:
        v,s = a["views"],a["state"]
        if v.shape!=VIEW_SHAPE or v.dtype!=np.uint8 or s.shape!=(STATE_DIMS[RESEARCH_SCHEMA],) or not np.isfinite(s).all():
            raise ValueError("Require exact original relative-feedback inputs")
        tcp = compose(evidence["base_in_world"],evidence["tcp_in_base"])
        return dict(views=v,state=s,instruction=a["instruction"].item(),close=close,tcp=tcp,evidence=str(raw),
                    encoded=str(model))


def crossed(pair, bits):
    wrist, overview, kin, grip = (pair[b] for b in bits)
    views = np.concatenate((wrist["views"][:2],overview["views"][2:]))
    state = grip["state"].copy()
    state[2:20],state[28:30] = kin["state"][2:20],kin["state"][28:30]
    state[26:28] = wrist["state"][26:28]
    return views,state


def outcome(scores):
    closing = scores[int(Action.CLOSE)]
    others = [(s,a) for a,s in enumerate(scores) if a!=int(Action.CLOSE)]
    runner, action = max(others)
    return closing-runner,Action(action).name


def run(original, shifted, out):
    a,b = (read(root/"protocol.json") for root in (original,shifted))
    adapter=Path(a["adapter"])
    if b["adapter"]!=str(adapter) or a["roles"]!=b["roles"] or a["job"]["site"]!=b["job"]["site"]:
        raise ValueError("Compare the same original target, checkpoint and physical branch conditions")
    artifacts = [original/"protocol.json",shifted/"protocol.json",shifted/"verified_fixed_world.json",
                 original/"verified_choice.json",Path(__file__),adapter]
    signed = (a["inputs"] | b["inputs"] | read(artifacts[2])["inputs"] | read(artifacts[3])["inputs"] |
              fingerprints(artifacts))
    require_hashes(signed)
    bank = {}
    for role in a["roles"]:
        pair = [read_input(root,role,signed) for root in (original,shifted)]
        gap, turn = pose_gap(*(p["tcp"] for p in pair))
        if (gap>.0015 or turn>.012 or pair[0]["instruction"]!=pair[1]["instruction"] or
                not pair[0]["close"]["accepted"] or pair[1]["close"]["accepted"]):
            raise ValueError("The real terminal views are not a matched accepted-and-rejected contrast")
        bank[role] = pair,gap,turn

    results = []
    with connect_vla(adapter,out.with_suffix(".log"),whole_task=True) as policy:
        if policy.metadata["view_schema"]!=RESEARCH_SCHEMA or policy.metadata["min_margin"]!=.12:
            raise ValueError("Replay cannot alter the original action vocabulary or acceptance criterion")
        for role,(pair,gap,turn) in bank.items():
            comparisons = []
            for bits in BITS:
                views,state = crossed(pair,bits)
                raw = policy.request(dict(views=base64.b64encode(views.tobytes()).decode("ascii"),
                                          state=state.tolist(),instruction=pair[0]["instruction"]))
                if len(set(bits))==1 and (
                        raw["action"]!=int(Action.CLOSE) or
                        not np.allclose(raw["scores"],pair[bits[0]]["close"]["scores"],rtol=0,atol=1e-5)):
                    raise ValueError("Exact recorded full logits did not replay on the same checkpoint")
                margin, runner = outcome(raw["scores"])
                comparisons.append(dict(source=bits,predicted=Action(raw["action"]).name,runner_up=runner,
                                         signed_close_margin=margin,accepted_close=margin>=.12,scores=raw["scores"]))
            x = {tuple(c["source"]):c["signed_close_margin"] for c in comparisons}
            def flip(k):
                return abs(x[(1,)*len(FACTORS)]-x[tuple(0 if j==k else 1 for j in range(len(FACTORS)))])
            effects = {f:float(np.mean([x[bits]-x[bits[:i]+(0,)+bits[i+1:]] for bits in BITS if bits[i]]))
                       for i,f in enumerate(FACTORS)}
            row = dict(profile=role,files=[z["encoded"] for z in pair],terminal_gap_m=gap,terminal_turn_rad=turn,
                       margins=dict(original=x[(0,)*len(FACTORS)],shifted=x[(1,)*len(FACTORS)]),
                       shifted_single_restore={f:x[tuple(0 if i==k else 1 for i in range(len(FACTORS)))]
                                               for k,f in enumerate(FACTORS)},
                       marginal_effects_from_shifted=effects,largest_shifted_single_change=FACTORS[max(range(len(FACTORS)),key=flip)],
                       combinations=comparisons)
            results.append(row)
            print(json.dumps({key:val for key,val in row.items() if key not in ("files","combinations")}),flush=True)
    save(out,dict(inputs=signed,factors=FACTORS,rows=results,
         scope="Counterfactual inference only; crossed sensor/kinematics arrays need not be physically realizable. "
               "No action dispatched, grasp, new training or threshold change."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("original","shifted","output"):
        parser.add_argument("--"+key,type=lambda val:Path(val).resolve(),required=True)
    x=parser.parse_args()
    run(x.original,x.shifted,x.output)
