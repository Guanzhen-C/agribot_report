"""Bounded camera/actuator synchronization with the original open-jaw limit."""

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import mobile_harvest_trials as trials
from .approach_capture import fingerprints
from .catalog import file_hash
from .contact_protocol import OPEN_M
from .joint_stations import read, save
from .stem_match_plan import pose_gap


HALF_ERROR_M = .0004
MAX_FRAME_JOINT_GAP_NS = 55_000_000
MAX_FRAMES = 6


def best_joint_sample(history, image_stamp, saved_jaws):
    if not history or not np.isfinite(saved_jaws).all() or np.max(abs(np.asarray(saved_jaws)-OPEN_M))>HALF_ERROR_M:
        return None
    near = min(history,key=lambda sample:abs(sample[0]-image_stamp))
    gap = abs(near[0]-image_stamp)
    actual = np.asarray(near[1])
    if gap>MAX_FRAME_JOINT_GAP_NS or not np.isfinite(actual).all() or np.max(abs(actual-OPEN_M))>HALF_ERROR_M:
        return None
    return near[0],actual.tolist()


def synchronized(base):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from .chain_oracle import FINGERS

    class SyncedOptics(base):
        def observe(self,step,suffix="",after=None):
            if self.phase not in ("pregrasp","at_stem"):
                return super().observe(step,suffix,after)
            arm = self.arm
            feedback = deque(maxlen=128)
            destination = self.directory/"optical_joint_samples.jsonl"
            pose0 = arm.wait_observation()["base_in_world"]
            tcp0 = self.current()
            with destination.open("a",buffering=1) as stream:
                def joined(m):
                    if not all(n in m.name for n in FINGERS):
                        return
                    stamp = m.header.stamp.sec*10**9+m.header.stamp.nanosec
                    row = [m.position[m.name.index(n)] for n in FINGERS]
                    if not np.isfinite(row).all():
                        return
                    feedback.append((stamp,row))
                    stream.write(json.dumps(dict(stamp_ns=stamp,jaws_m=row),allow_nan=False)+"\n")

                sub = arm.create_subscription(JointState,"/joint_states",joined,qos_profile_sensor_data)
                try:
                    for attempt in range(MAX_FRAMES):
                        tagged = suffix if attempt==0 else suffix+f"_jaw_sync_{attempt}"
                        obs = super().observe(step,tagged,after)
                        path = self.directory/"raw"/f"step_{step:02d}{tagged}.npz"
                        with np.load(path,allow_pickle=False) as f:
                            actual = f["joint_positions"][-2:].tolist()
                            t = int(f["depth_stamp_ns"])
                        paired = best_joint_sample(feedback,t,actual)
                        arm.event("native_optical_joint_sync",frame=str(path),sha256=file_hash(path),step=step,attempt=attempt,
                                  depth_stamp_ns=t,frame_jaws_m=actual,joint_stamp_ns=paired[0] if paired else None,
                                  joint_sample_m=paired[1] if paired else None,accepted=paired is not None)
                        if paired is not None:
                            return obs
                        after = obs[2],obs[3]
                        if attempt==1:
                            if (not arm.parking_engaged or arm.report.get("held_fruit") or self.close_stamp is not None
                                    or np.max(abs(np.asarray(arm.opening())*OPEN_M-OPEN_M))>.002):
                                raise RuntimeError("Cannot refresh the original open-jaw state safely")
                            arm.fingers(OPEN_M)
                        fresh = arm.wait_observation()["base_in_world"]
                        d,r = pose_gap(fresh,pose0)
                        dt,dr = pose_gap(tcp0,self.current())
                        if d>.004 or r>.018 or dt>.001 or dr>.012:
                            raise RuntimeError("Arm or base moved during the synchronized optical window")
                finally:
                    arm.destroy_subscription(sub)
            raise RuntimeError("No fresh image paired with the original measured open-jaw state")

    return SyncedOptics


def freeze(original, single_reset, output):
    cfg,diagnostic = trials.checked(original),trials.checked(single_reset)
    if diagnostic.get("previous")!=str(original) or diagnostic["trials"]!=cfg["trials"]:
        raise ValueError("Keep the identical target, cases and route")
    files = [original/"trial.json",single_reset/"trial.json",Path(__file__)]
    for root in (original,single_reset):
        for case in cfg["trials"]:
            for mode in case["order"]:
                target = root/"runs"/f"tree_{case['tree']:03d}_{mode}"
                exit_path = target.with_suffix(".exit.json")
                if read(exit_path)["code"]==0:
                    raise ValueError("This matched follow-up is for the recorded unsuccessful pair")
                files.extend([exit_path,target/"harvest.json"])
    output.mkdir(parents=True,exist_ok=False)
    save(output/"trial.json",cfg|dict(inputs=cfg["inputs"]|diagnostic["inputs"]|fingerprints(files),
        original=str(original),single_reset=str(single_reset),
        scope="Post-diagnostic bounded sensor synchronization. Unchanged VLA checks and no synthetic or substituted measurements."))


def run(root,tree,mode,output):
    from . import stem_transport_centered as centered

    cfg = trials.checked(root)
    if "single_reset" not in cfg:
        raise ValueError("Use the fixed bounded capture protocol")
    original = centered.CenteredRollout
    try:
        centered.CenteredRollout = synchronized(original)
        trials.run(root,tree,mode,output)
    finally:
        centered.CenteredRollout = original


def batch(root):
    cfg = trials.checked(root)
    results = root/"runs"
    results.mkdir(exist_ok=False)
    for case in cfg["trials"]:
        for mode in case["order"]:
            name = f"tree_{case['tree']:03d}_{mode}"
            target = results/name
            argv = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--tree",str(case["tree"]),
                    "--mode",mode,"--output",str(target)]
            with target.with_suffix(".log").open("x",buffering=1) as stream:
                print(json.dumps(dict(run=name,state="started")),flush=True)
                result = subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,check=False)
            save(target.with_suffix(".exit.json"),dict(argv=argv,tree=case["tree"],mode=mode,code=result.returncode))
            print(json.dumps(dict(run=name,code=result.returncode)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for n in ("original","single-reset","root","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve())
    p.add_argument("--tree",type=int)
    p.add_argument("--mode",choices=trials.MODES)
    a = p.parse_args()
    if a.action=="freeze" and all((a.original,a.single_reset,a.output)):
        freeze(a.original,a.single_reset,a.output)
    elif a.action=="run" and all((a.root,a.tree,a.mode,a.output)):
        run(a.root,a.tree,a.mode,a.output)
    elif a.action=="batch" and a.root:
        batch(a.root)
    else:
        p.error("Provide the bounded capture study configuration")


if __name__=="__main__":
    main()
