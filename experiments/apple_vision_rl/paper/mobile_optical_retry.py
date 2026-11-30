"""Separate post-diagnostic retry with measured open-jaw RGB-D before the VLA vote."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import mobile_harvest_trials as main_trial
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .contact_protocol import OPEN_M
from .heldout_results import unique
from .joint_stations import read, save
from .stem_match_plan import pose_gap


def freeze(previous, output):
    cfg = main_trial.checked(previous)
    raw = []
    for case in cfg["trials"]:
        for mode in case["order"]:
            directory = previous/"runs"/f"tree_{case['tree']:03d}_{mode}"
            end = directory.with_suffix(".exit.json")
            event = directory/"harvest.json"
            outcome = unique(read(event)["events"],"failed")
            if read(end)["code"]==0 or outcome is None:
                raise ValueError("This diagnostic must preserve the native, separately failed pair")
            raw.extend([end,event])
    output.mkdir(parents=True,exist_ok=False)
    save(output/"trial.json",cfg|dict(inputs=cfg["inputs"]|fingerprints([previous/"trial.json",Path(__file__),*raw]),
        previous=str(previous),scope="Post-diagnostic match. Same route, checkpoint, contact settings and apple; clear open jaws before new VLA frames."))


def with_open_feedback(base):
    class OpenOptics(base):
        def observe(self,step,suffix="",after=None):
            # Reopen only while parked and before contact. Never override a VLA action or its confidence.
            if self.phase in ("selected","pregrasp"):
                arm = self.arm
                original = np.asarray(arm.opening())*OPEN_M
                if np.max(abs(original-OPEN_M))>.00022:
                    if (not arm.parking_engaged or arm.report.get("held_fruit") or
                            np.max(abs(original-OPEN_M))>.002):
                        raise RuntimeError("Pre-contact open-jaw recheck is not authorized")
                    first = arm.wait_observation()["base_in_world"]
                    tcp = self.current()
                    arm.fingers(OPEN_M)
                    final = arm.wait_observation()["base_in_world"]
                    measured = np.asarray(arm.opening())*OPEN_M
                    gap,angle = pose_gap(tcp,self.current())
                    shift,rotation = pose_gap(first,final)
                    ok = (np.max(abs(measured-OPEN_M))<=.0004 and gap<=.001 and angle<=.012
                          and shift<=.004 and rotation<=.018)
                    arm.event("native_open_jaw_recheck",step=step,phase=self.phase,frame_suffix=suffix,
                              origin_m=original.tolist(),feedback_m=measured.tolist(),accepted=bool(ok),
                              tcp_delta_m=gap,base_delta_m=shift)
                    if not ok:
                        raise RuntimeError("Could not reestablish the measured open-jaw optical state")
            return super().observe(step,suffix,after)

    return OpenOptics


def run(root,tree,mode,output):
    from . import stem_view_recovery as optics, stem_transport_centered as exact

    cfg = main_trial.checked(root)
    if "previous" not in cfg:
        raise ValueError("Use a new sealed post-diagnostic paired run")
    old = optics.execute

    def execute(path,destination):
        connected = optics.wrist_handoff.execute

        def confirmed(handoff,later):
            controller = exact.CenteredRollout
            try:
                exact.CenteredRollout = with_open_feedback(controller)
                return connected(handoff,later)
            finally:
                exact.CenteredRollout = controller

        try:
            optics.wrist_handoff.execute = confirmed
            return old(path,destination)
        finally:
            optics.wrist_handoff.execute = connected

    try:
        optics.execute = execute
        main_trial.run(root,tree,mode,output)
    finally:
        optics.execute = old


def batch(root):
    cfg = main_trial.checked(root)
    directory = root/"runs"
    directory.mkdir(exist_ok=False)
    for row in cfg["trials"]:
        for mode in row["order"]:
            code = f"tree_{row['tree']:03d}_{mode}"
            destination = directory/code
            cli = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--tree",str(row["tree"]),
                   "--mode",mode,"--output",str(destination)]
            with destination.with_suffix(".log").open("x",buffering=1) as f:
                print(json.dumps(dict(name=code,state="started")),flush=True)
                proc = subprocess.run(cli,stdout=f,stderr=subprocess.STDOUT,check=False)
            save(destination.with_suffix(".exit.json"),dict(argv=cli,tree=row["tree"],mode=mode,code=proc.returncode,
                 protocol_sha256=file_hash(root/"trial.json")))
            print(json.dumps(dict(name=code,code=proc.returncode)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for n in ("previous","root","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve())
    p.add_argument("--tree",type=int)
    p.add_argument("--mode",choices=main_trial.MODES)
    a = p.parse_args()
    if a.action=="freeze" and a.previous and a.output:
        freeze(a.previous,a.output)
    elif a.action=="run" and all((a.root,a.tree,a.mode,a.output)):
        run(a.root,a.tree,a.mode,a.output)
    elif a.action=="batch" and a.root:
        batch(a.root)
    else:
        p.error("Provide the separated, registered paired case")


if __name__=="__main__":
    main()
