"""Separate the base publisher's system time from the Gazebo camera deadline."""

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from . import orchard_rolling_settle as feedback
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE


CLOCK_SCHEMA = "wall-base-sim-optics-v1"


class SourceClockPark(feedback.RollingPark):
    def wait(self):
        import rclpy

        arm = self.arm
        if not arm.parking_engaged:
            return self.original()
        end = time.monotonic()+.065
        while time.monotonic() < end:
            rclpy.spin_once(arm,timeout_sec=.005)
            sample = arm.observation
            now = time.time_ns()
            # FruitObserver timestamps these samples on the system clock, not on /clock.
            if (sample is not None and all(math.isfinite(sample[k]) for k in ("stamp","base_speed","base_yaw_rate")) and
                    sample["base_speed"]<=.035 and abs(sample["base_yaw_rate"])<=.05 and
                    self.window.covers(now,sample["stamp"]) and
                    max(time.monotonic()-arm.received,time.monotonic()-arm.joint_receipt)<=.20):
                self.stream.write(json.dumps(dict(accepted_ns=now,first_ns=self.window.first,
                    latest_ns=self.window.latest,accepted_sim_ns=arm.get_clock().now().nanoseconds,
                    source_clock="system"))+"\n")
                return copy.deepcopy(sample)
        return self.original()


def freeze(source, root):
    from .orchard_deadline_harvest import SCHEMA as DEADLINE

    cfg = read(source/"comparison.json")
    require_hashes(cfg["inputs"])
    if cfg["deadline_schema"]!=DEADLINE:
        raise ValueError("Expected the original deadline timing treatment")
    root.mkdir(exist_ok=False,parents=True)
    row, = [r for r in cfg["rows"] if r["final_status"]=="scheduled"]
    slug = f"tree_{row['tree']:03d}"
    prior = source/slug/"learned"
    code = fingerprints([Path(__file__),Path(feedback.__file__),source/"comparison.json",prior/"trial.json"])
    for condition,lag in (("observed",0.),("delayed",2.5)):
        branch = root/condition
        comparison = branch/"comparison.json"
        target = branch/slug/"learned"
        target.mkdir(parents=True)
        save(comparison,cfg|dict(inputs=cfg["inputs"]|code,clock_schema=CLOCK_SCHEMA,
             feedback_schema=feedback.SCHEMA,sensor_lag_s=lag,
             scope="Same-tree timing diagnostic. Base and optical data are validated in their own clock domains."))
        save(target/"cohort.json",read(prior/"cohort.json"))
        old = read(prior/"trial.json")
        save(target/"trial.json",old|dict(inputs=old["inputs"]|code|fingerprints([comparison,target/"cohort.json"])))


def trial(root, output):
    if read(root/"comparison.json")["clock_schema"]!=CLOCK_SCHEMA:
        raise ValueError("Missing split clock experiment")
    before = feedback.RollingPark
    try:
        feedback.RollingPark = SourceClockPark
        feedback.trial(root,output)
    finally:
        feedback.RollingPark = before


def run(root):
    for condition in ("observed","delayed"):
        branch = root/condition
        cfg = read(branch/"comparison.json")
        row, = [r for r in cfg["rows"] if r["final_status"]=="scheduled"]
        tree = row["tree"]
        folder = branch/f"tree_{tree:03d}"/"learned"/"runs"
        folder.mkdir()
        out = folder/f"tree_{tree:03d}_{WRIST_MODE}"
        av = [sys.executable,"-m",__spec__.name,"trial","--root",str(branch),"--output",str(out)]
        with out.with_suffix(".log").open("x",buffering=1) as fp:
            code = subprocess.run(av,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(out.with_suffix(".exit.json"),dict(argv=av,tree=tree,mode=WRIST_MODE,code=code))
        print(json.dumps(dict(condition=condition,code=code,path=str(out))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","trial"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--source",type=lambda s:Path(s).resolve())
    p.add_argument("--output",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.action=="freeze" and a.source:
        freeze(a.source,a.root)
    elif a.action=="run":
        run(a.root)
    elif a.action=="trial" and a.output:
        trial(a.root,a.output)
    else:
        p.error("Supply source timing protocol or run output")


if __name__=="__main__":
    main()
