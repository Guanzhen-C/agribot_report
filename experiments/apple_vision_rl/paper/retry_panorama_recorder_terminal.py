"""Reacquire shifted training poses with their genuine terminal hold and native guards."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time
from unittest.mock import patch

from . import collect_shifted_panorama_training as shifted
from . import collect_side_overview_demonstrations as capture
from . import orchard_physical_pick as physical, orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


PURPOSE = "shifted_original_panorama_terminal_recorder_retry_v1"


def register(source,out):
    p = source/"protocol.json"
    doc = read(p)
    if doc["purpose"]!=shifted.PURPOSE or not (source/"summary.json").is_file():
        raise ValueError("Start only after the original shifted collection reached a terminal state")
    pins = doc["inputs"]|fingerprints([p,Path(__file__),source/"summary.json"])
    tasks = []
    for task in doc["tasks"]:
        root = source/"trials"/task["key"]
        receipt = source/"results"/(task["key"]+".json")
        result = read(receipt)
        physical_pick, raw = root/"physical_pick.json",root/"continuous"/task["site"]/"recording.json"
        if result["case"]!=task:
            raise ValueError("A shifted recording receipt refers to another original task")
        if result["verified"] or not result["exit"]:
            continue
        harvest,log = root/"harvest.json",receipt.with_suffix(".log")
        if not harvest.is_file():
            continue
        evidence = log.read_text()
        events = read(harvest)["events"]
        confirmed = {e["event"] for e in events}
        if (not physical_pick.exists() and "continuous_bilateral_dwell" not in confirmed
                and "Collision-free IK unavailable" in evidence and "orchard_branches" in evidence):
            pins |= fingerprints([receipt,harvest,log,root/"physical_trial_plan.json"])
            tasks.append(task|dict(retry_reason="rehearse_other_approach_angles"))
            continue
        if not physical_pick.is_file() or not raw.is_file() or read(raw)["terminal_hold_observed"]:
            continue
        pick = read(physical_pick)
        last_hold = [e for e in events if e["event"]=="transit_gripper_hold"]
        finished_stow = [e for e in events if e["event"]=="arm_stowed"]
        if (pick["site"]!=task["site"] or len(pick["tray_positions"])!=5 or len(finished_stow)!=1
                or not last_hold or last_hold[-1]["sim_time"]<finished_stow[0]["sim_time"]
                or not set(batch.NATIVE_STAGES)<=confirmed
                or "Missing actual terminal hold" not in evidence):
            continue
        pins |= pick["inputs"]|pick["evidence"]|fingerprints([receipt,physical_pick,raw,log])
        tasks.append(task|dict(retry_reason="await_real_recorder_confirmation"))
    if not tasks:
        print(json.dumps(dict(qualified_recorder_retries=0)),flush=True)
        return False
    require_hashes(pins)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",doc|dict(tasks=tasks,purpose=PURPOSE,inputs=pins,scope="Reacquire the same original poses. "
         "Wait for the real terminal recorder signal; pre-contact branch refusals may rehearse other angles through stock MoveIt."))
    print(json.dumps(dict(qualified_retries={reason:sum(t["retry_reason"]==reason for t in tasks)
                     for reason in sorted({t["retry_reason"] for t in tasks})})),flush=True)
    return True


def worker(root,key):
    experiment = read(root/"protocol.json")
    if experiment["purpose"]!=PURPOSE:
        raise ValueError("Read the exact recorder-only retry protocol")
    task, = [t for t in experiment["tasks"] if t["key"]==key]
    out = root/"trials"/key
    recorder, make_teacher, observe = None, physical.teacher_class, physical.observe_dense

    @contextmanager
    def expose(output):
        nonlocal recorder
        with observe(output) as active:
            recorder = active
            yield active

    def teacher(*args):
        class WithTerminalRecorder(make_teacher(*args)):
            def transit_hold(self, enabled):
                super().transit_hold(enabled)
                if enabled and any(e["event"]=="arm_stowed" for e in self.report["events"]):
                    ready = out/"continuous"/task["site"]/"recording.json"
                    deadline = time.monotonic()+4.
                    while time.monotonic()<deadline:
                        if recorder is not None and recorder.hold is True and recorder.stream is None and ready.is_file():
                            if read(ready)["terminal_hold_observed"] is True:
                                return
                        time.sleep(.025)
                    raise TimeoutError("The actual recorder has not acknowledged terminal stow hold")
        return WithTerminalRecorder

    if task["retry_reason"]=="await_real_recorder_confirmation":
        selected = capture.teacher.feedback.worker
    elif task["retry_reason"]=="rehearse_other_approach_angles":
        selected = capture.teacher.worker
    else:
        raise ValueError("Unregistered demonstration retry strategy")
    with (patch.object(physical,"observe_dense",expose),patch.object(physical,"teacher_class",teacher),
          patch.object(capture.teacher,"worker",selected)):
        capture.worker(root,key)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    p.add_argument("command",choices=("run","worker"))
    p.add_argument("--root",type=path,required=True)
    p.add_argument("--source",type=path)
    p.add_argument("--key")
    a = p.parse_args()
    if a.command=="worker":
        worker(a.root,a.key)
    elif a.source is None:
        p.error("The original terminal shifted-data campaign is required")
    elif register(a.source,a.root):
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
