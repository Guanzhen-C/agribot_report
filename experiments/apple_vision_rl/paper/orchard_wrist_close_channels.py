"""Isolate the three recorded wrist input channels without changing the runtime policy."""

import argparse
import base64
import itertools
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA
from vla_wire import connect_vla
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_stop_close_factors import outcome, read_input


CHANNELS = ("wrist_rgb","wrist_depth","depth_summary")
BITS = tuple(itertools.product((0,1),repeat=3))


def replace_wrist(original, moved, group):
    """Hold the moved chassis overview and other state fixed in every inference."""
    examples = (original,moved)
    images = moved["views"].copy()
    state = moved["state"].copy()
    images[0] = examples[group[0]]["views"][0]
    images[1] = examples[group[1]]["views"][1]
    state[26:28] = examples[group[2]]["state"][26:28]
    return images,state


def run(original, shifted, factors, out):
    p = read(factors)
    prior, fresh = original/"protocol.json", shifted/"protocol.json"
    a, b = read(prior), read(fresh)
    if a["adapter"]!=b["adapter"] or a["job"]["site"]!=b["job"]["site"]:
        raise ValueError("Both endpoints must come from the same registered branch and native model")
    adapter = Path(a["adapter"])
    sig = p["inputs"] | a["inputs"] | b["inputs"] | fingerprints([factors,prior,fresh,adapter,Path(__file__)])
    require_hashes(sig)
    result = []
    with connect_vla(adapter,out.with_suffix(".log"),whole_task=True) as model:
        if model.metadata["view_schema"]!=RESEARCH_SCHEMA or model.metadata["min_margin"]!=.12:
            raise ValueError("Do not change the original commissioned decision schema")
        for row in p["rows"]:
            role = row["profile"]
            old,new = (read_input(d,role,sig) for d in (original,shifted))
            if [old["encoded"],new["encoded"]]!=row["files"]:
                raise ValueError("Exchanging wrist channels requires the exact previous endpoint evidence")
            pairs = []
            for bits in BITS:
                images,state = replace_wrist(old,new,bits)
                action = model.request(dict(views=base64.b64encode(images.tobytes()).decode("ascii"),
                                            state=state.tolist(),instruction=new["instruction"]))
                margin,runner = outcome(action["scores"])
                expected = ((1,1,1,1) if bits==(1,1,1) else (0,1,1,1) if bits==(0,0,0) else None)
                if expected is not None:
                    source, = [v["scores"] for v in row["combinations"] if tuple(v["source"])==expected]
                    if not np.allclose(source,action["scores"],rtol=0,atol=1e-5):
                        raise ValueError("Exact wrist exchange did not match the registered comparator")
                pairs.append(dict(source=bits,action=Action(action["action"]).name,margin=margin,runner=runner,
                                  close_accepted=margin>=.12,scores=action["scores"]))
            values = {tuple(x["source"]):x["margin"] for x in pairs}
            result.append(dict(profile=role,old_summary=old["state"][26:28].tolist(),
                               shifted_summary=new["state"][26:28].tolist(),terminal_gap_m=row["terminal_gap_m"],
                               shifted_margin=values[(1,1,1)],restored_margin=values[(0,0,0)],
                               restore_individual={name:values[tuple(0 if i==j else 1 for j in range(3))]
                                                   for i,name in enumerate(CHANNELS)},
                               combinations=pairs))
            print(json.dumps({k:v for k,v in result[-1].items() if k!="combinations"}),flush=True)
    save(out,dict(inputs=sig,rows=result,channels=CHANNELS,scope="Crossed offline inputs only; "
         "derived summaries may not match the exchanged sensor at intermediate combinations. No action dispatch."))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original","shifted","factors","output"):
        parser.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=True)
    args = parser.parse_args()
    run(args.original,args.shifted,args.factors,args.output)
