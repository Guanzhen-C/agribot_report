"""Carry actual settled feedback between consecutive actions in the private simulator."""

import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "orchard-observed-rolling-settle-v1"
STILL_NS = 300_000_000
MAX_TICK_GAP_NS = 110_000_000
MAX_RECEIPT_AGE_NS = 150_000_000


@dataclass
class StillWindow:
    first: int | None = None
    latest: int | None = None

    def update(self, sample):
        stamp_s = sample["stamp"]
        speed, yaw_rate = sample["base_speed"], sample["base_yaw_rate"]
        if not all(math.isfinite(x) for x in (stamp_s,speed,yaw_rate)) or speed>.035 or abs(yaw_rate)>.05:
            self.first = self.latest = None
            return
        stamp = round(stamp_s*1e9)
        if stamp<=0:
            self.first = self.latest = None
            return
        if self.latest is None or not 0<=stamp-self.latest<=MAX_TICK_GAP_NS:
            self.first = stamp
        self.latest = stamp

    def covers(self, now_ns, desired_stamp_s):
        if self.first is None or self.latest is None:
            return False
        desired = round(desired_stamp_s*1e9)
        return self.latest==desired and self.latest-self.first>=STILL_NS and 0<=now_ns-self.latest<=MAX_RECEIPT_AGE_NS


class RollingPark:
    def __init__(self, arm, stream):
        from std_msgs.msg import String

        self.arm, self.stream = arm, stream
        self.window = StillWindow()
        self.original = arm.wait_observation
        self.subscriber = arm.create_subscription(String,"/hil/fruit/observations",self.sample,2)
        arm.wait_observation = self.wait

    def sample(self, message):
        data = json.loads(message.data)
        self.window.update(data)
        self.stream.write(json.dumps(dict(sample=dict(stamp=data["stamp"],base_speed=data["base_speed"],
             base_yaw_rate=data["base_yaw_rate"]),receipt_ns=self.arm.get_clock().now().nanoseconds))+"\n")

    def wait(self):
        import rclpy

        arm = self.arm
        if not arm.parking_engaged:
            return self.original()
        # Prefer feedback already observed during the previous checked motion. Do not re-use an old pose.
        for _ in range(3):
            rclpy.spin_once(arm,timeout_sec=.005)
            sample = arm.observation
            now = arm.get_clock().now().nanoseconds
            if (sample is not None and all(math.isfinite(sample[k]) for k in ("stamp","base_speed","base_yaw_rate")) and
                    sample["base_speed"]<=.035 and abs(sample["base_yaw_rate"])<=.05 and
                    self.window.covers(now,sample["stamp"]) and
                    max(time.monotonic()-arm.received,time.monotonic()-arm.joint_receipt)<=.20):
                self.stream.write(json.dumps(dict(accepted_ns=now,first_ns=self.window.first,
                                                   latest_ns=self.window.latest))+"\n")
                return copy.deepcopy(sample)
        return self.original()

    def close(self):
        self.arm.wait_observation = self.original
        self.arm.destroy_subscription(self.subscriber)


def attach(base,config,lag_s):
    import rclpy
    from task_vla_wire import Action

    from .orchard_deadline_harvest import bridge

    class RollingSettle(bridge(base,config)):
        _park_stream = None
        _release = None

        def run(self, **kwargs):
            try:
                return super().run(**kwargs)
            finally:
                self._park_close()

        def _park_close(self):
            if self._release is not None:
                self._release.close()
                self._park_stream.close()
                self._release = None

        def execute(self, action):
            if action==Action.ADVANCE and not self.axis_interference:
                self._park_stream = (self.arm.output.parent/"rolling_park_feedback.jsonl").open("x",buffering=1)
                self._release = RollingPark(self.arm,self._park_stream)
            if action==Action.CLOSE:
                # Pre-close loaded-state verification and physical closure keep the original wait implementation.
                self._park_close()
            return super().execute(action)

        def anchor(self, data, distance):
            result = super().anchor(data,distance)
            if (lag_s and result is not None and self.approach_frame is not None and
                    self.approach_frame[1]=="_deadline_canonical_0"):
                arm = self.arm
                begin = arm.get_clock().now().nanoseconds
                until = begin+round(lag_s*1e9)
                wall_timeout = time.monotonic()+15.
                while arm.get_clock().now().nanoseconds<until:
                    if time.monotonic()>wall_timeout or not arm.parking_engaged:
                        raise RuntimeError("Isolated compute-delay injection lost the simulated clock or park")
                    rclpy.spin_once(arm,timeout_sec=.02)
                arm.event("orchard_isolated_delay",requested_s=lag_s,start_ns=begin,
                          finish_ns=arm.get_clock().now().nanoseconds,anchor_ns=result["stamp"])
            return result

    return RollingSettle


def freeze(source, root):
    from .orchard_deadline_harvest import SCHEMA as DEADLINE

    conf = read(source/"comparison.json")
    require_hashes(conf["inputs"])
    if conf["deadline_schema"]!=DEADLINE:
        raise ValueError("Expected the original deadline timing treatment")
    root.mkdir(exist_ok=False,parents=True)
    row, = [r for r in conf["rows"] if r["final_status"]=="scheduled"]
    slug = f"tree_{row['tree']:03d}"
    prior = source/slug/"learned"
    frozen = fingerprints([Path(__file__),source/"comparison.json",prior/"trial.json"])
    for label,lag in (("observed",0.),("delayed",2.5)):
        folder = root/label
        comparison = folder/"comparison.json"
        trial = folder/slug/"learned"
        trial.mkdir(parents=True)
        save(comparison,conf|dict(inputs=conf["inputs"]|frozen,feedback_schema=SCHEMA,sensor_lag_s=lag,
             scope="Software-only same-tree timing diagnostic with live rolling parked-state proof. "
                   "Normal and deliberately delayed branches are reported separately."))
        save(trial/"cohort.json",read(prior/"cohort.json"))
        old = read(prior/"trial.json")
        save(trial/"trial.json",old|dict(inputs=old["inputs"]|frozen|fingerprints([comparison,trial/"cohort.json"])))


def run(root):
    import subprocess
    import sys

    for label in ("observed","delayed"):
        path = root/label
        spec = read(path/"comparison.json")
        row, = [r for r in spec["rows"] if r["final_status"]=="scheduled"]
        from .orchard_native_direction_pair import WRIST_MODE
        folder = path/f"tree_{row['tree']:03d}"/"learned"/"runs"
        folder.mkdir()
        run_dir = folder/f"tree_{row['tree']:03d}_{WRIST_MODE}"
        command = [sys.executable,"-m",__spec__.name,"trial","--root",str(path),"--output",str(run_dir)]
        with run_dir.with_suffix(".log").open("x",buffering=1) as fp:
            code = subprocess.run(command,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(run_dir.with_suffix(".exit.json"),dict(argv=command,tree=row["tree"],mode=WRIST_MODE,code=code))
        print(json.dumps(dict(condition=label,code=code,output=str(run_dir))),flush=True)


def trial(root, output):
    from . import orchard_native_direction_pair, terminal_view_switch

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Rolling feedback and test delay are exclusive to private Gazebo")
    spec = read(root/"comparison.json")
    require_hashes(spec["inputs"])
    if spec["feedback_schema"]!=SCHEMA or spec["sensor_lag_s"] not in (0.,2.5):
        raise ValueError("Unknown isolated feedback condition")
    row, = [r for r in spec["rows"] if r["final_status"]=="scheduled"]
    before = terminal_view_switch.bridge
    try:
        terminal_view_switch.bridge = lambda base,cfg:attach(base,cfg,spec["sensor_lag_s"])
        orchard_native_direction_pair.run(root,row["tree"],"learned",output)
    finally:
        terminal_view_switch.bridge = before


def main():
    import argparse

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
        p.error("Supply the original experiment or the isolated trial output")


if __name__=="__main__":
    main()
