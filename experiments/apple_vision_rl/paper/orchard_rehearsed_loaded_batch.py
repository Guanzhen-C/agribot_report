"""Apply the physically validated grasp rehearsal to witnessed but undelivered fruit."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_loaded_grasp_ros_requests as native, orchard_loaded_grasp_selection as trial
from . import orchard_stowed_feedback_retry as feedback
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def prepare(sources, progress, output, excluded):
    witnesses = read(progress)
    pins = witnesses["inputs"] | fingerprints([progress, Path(__file__), Path(native.__file__), Path(trial.__file__)])
    tasks, seen, base = [], set(excluded), None
    for folder in sources:
        path = folder/"protocol.json"
        cfg = read(path)
        if cfg["schema"] not in (feedback.batch.SCHEMA, trial.frontier.SCHEMA) or not cfg.get("fixture"):
            raise ValueError("Require an original fixed software-only batch and preserved raw attempts")
        if base is None:
            base = cfg
        if any(cfg[f] != base[f] for f in ("schema","source","fixture","bench")):
            raise ValueError("All retries in a process need the same verified plant and taxonomy")
        pins |= cfg["inputs"] | fingerprints([path])
        for case in cfg["tasks"]:
            site, key = case["site"],case["key"]
            published = witnesses["sites"][site]
            if site in seen or published["stationary_native"] or published["tree"] in trial.frontier.RESERVED:
                continue
            result = folder/"results"/(key+".json")
            log = result.with_suffix(".log")
            trace = folder/"trials"/key/"stem_trace.jsonl"
            receipt = read(result)
            if receipt["case"] != case:
                raise ValueError("The retry must preserve the source station and task")
            if (receipt["verified"] or not trace.is_file() or
                    "No branch-continuous MoveIt-checked loaded path fits the original tray" not in log.read_text()):
                continue
            if not any(r["event"]=="break" and r["left"] and r["right"] for r in trial.hold.trace_rows(trace)):
                continue
            pins.update(fingerprints([result,log,trace]))
            tasks.append(case)
            seen.add(site)
    if not tasks or len({r["key"] for r in tasks})!=len(tasks):
        raise ValueError("No distinct still-undelivered original fruit with a witnessed physical break")
    require_hashes(pins)
    output.mkdir(parents=True,exist_ok=False)
    save(output/"protocol.json",base|dict(tasks=tasks,inputs=pins,
         scope="Same original stop and plant; rehearse grip and loaded transport before executing, keep old failures."))
    print(json.dumps(dict(attempts=len(tasks), sites=[r["site"] for r in tasks])), flush=True)


def worker(root,key):
    schema = read(root/"protocol.json")["schema"]
    with patch.object(trial.custody,"request_plan",native.request_plan):
        if schema == trial.frontier.SCHEMA:
            return trial.worker(root,key)
        pick = trial.frontier.physical.run_pick

        def acquire(arm,model,trace,angles,depth,mode):
            directions, side = trial.select(arm,model,angles,depth)
            arm.rehearsed_twist_sign = side
            return pick(arm,model,trace,directions,depth,mode)

        with (patch.object(trial.orbit,"carry",trial.custody.carry),patch.object(trial.orbit,"SLOTS",trial.SLOTS),
              patch.object(trial.custody,"ROTATIONS",trial.ROTATIONS),
              patch.object(feedback.adaptive,"Twist",trial.RehearsedTwist),
              patch.object(trial.frontier.physical,"run_pick",acquire)):
            feedback.worker(root,key)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","run","worker"))
    path=lambda s:Path(s).resolve()
    p.add_argument("--root",type=path,required=True)
    p.add_argument("--source",type=path,action="append",default=[])
    p.add_argument("--exclude",action="append",default=[])
    p.add_argument("--progress",type=path)
    p.add_argument("--key")
    a=p.parse_args()
    if a.command=="prepare":
        if not (a.source and a.progress):
            p.error("Register frozen inputs and newest combined evidence before retrying")
        prepare(a.source,a.progress,a.root,a.exclude)
    elif a.command=="worker":
        worker(a.root,a.key)
    else:
        with patch.object(feedback.batch,"__spec__",__spec__):
            feedback.batch.campaign(a.root)
