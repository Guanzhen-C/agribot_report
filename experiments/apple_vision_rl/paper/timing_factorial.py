"""Swap synchronized approach measurements in offline VLA inference only."""

import argparse
import base64
from itertools import product
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA, STATE_DIMS
from vla_wire import connect_vla
from .catalog import file_hash
from .joint_stations import read, save


def approach_pair(directory, fingerprints):
    path = directory/"harvest.json"
    fingerprints[str(path)] = file_hash(path)
    rows = read(path)["events"]
    proof = next(e for e in rows if e["event"] == "vla_task_completed")
    if proof["scripted_demonstration"] is not False:
        raise ValueError("Use a complete learned-policy trace")
    chosen = []
    events = [e for e in rows if e["event"] == "task_policy_step"]
    for phase, action in (("pregrasp", "ADVANCE"), ("at_stem", "CLOSE")):
        event, = [e for e in events if e["guard_state"] == phase and e["action"] == action and e["model"] == proof["model"]]
        file = directory/event["model_input"]
        fingerprints[str(file)] = file_hash(file)
        with np.load(file, allow_pickle=False) as f:
            chosen.append((f["views"], f["state"], str(f["instruction"].item()), event))
    a, b = chosen
    if (a[2] != b[2] or a[1].shape != b[1].shape or a[1].shape != (STATE_DIMS[RESEARCH_SCHEMA],) or
            not np.array_equal(a[1][20:26], b[1][20:26]) or a[3]["wrist_stamp_ns"] >= b[3]["wrist_stamp_ns"]):
        raise ValueError("The paired approach must hold language and pre-closure contact feedback fixed")
    return chosen


def mixed(pair, wrist, overview, pose):
    # The two depth-shape scalars must travel with wrist depth, not kinematics.
    pictures = np.concatenate((pair[wrist][0][:2], pair[overview][0][2:]))
    state = pair[pose][1].copy()
    state[26:28] = pair[wrist][1][26:28]
    return pictures, state


def run(args):
    output, adapter = args.output.resolve(), args.adapter.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = {str(p):file_hash(p) for p in (adapter, Path(__file__).resolve())}
    matched = [(p.resolve(), approach_pair(p.resolve(), inputs)) for p in args.episode]
    save(output/"plan.json", dict(inputs=inputs, episodes=[str(p) for p, _ in matched],
        factors=("wrist_rgbd_and_depth_shape", "chassis_rgb", "joint_and_tcp_feedback"),
        endpoint="Original CLOSE score minus ADVANCE score. Intermediate swaps are not feasible sensor states and never drive an actuator."))
    with connect_vla(adapter, output/"smolvla.log", whole_task=True) as client:
        if client.metadata["view_schema"] != RESEARCH_SCHEMA:
            raise ValueError("Factorial replay requires the relative feedback state contract")
        results = []
        for folder, pair in matched:
            table = {}
            for bits in product(range(2), repeat=3):
                pictures, state = mixed(pair, *bits)
                values = client.request(dict(views=base64.b64encode(pictures.tobytes()).decode("ascii"),
                                             state=state.tolist(), instruction=pair[0][2]))
                raw = values["scores"]
                table["".join(map(str, bits))] = dict(action=Action(values["action"]).name,
                    margin=values["margin"], close_minus_advance=raw[Action.CLOSE]-raw[Action.ADVANCE], scores=raw)
            for index, bits in enumerate(("000", "111")):
                original = pair[index][3]
                if not np.allclose(table[bits]["scores"], original.get("native_scores", original["scores"]), atol=.005):
                    raise ValueError("The original physically matched input could not be reproduced")
            saved = {"episode":str(folder), "bits_meaning":"0 is pregrasp, 1 is at stem", "rows":table}
            results.append(saved)
            print(json.dumps(dict(episode=folder.name,
                scores={key: round(row["close_minus_advance"], 4) for key,row in table.items()})), flush=True)
    save(output/"scores.json", dict(results=results, plan_sha256=file_hash(output/"plan.json")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--episode", type=Path, action="append", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
