"""Wait for measured rest within a bounded, command-free approach envelope."""

import argparse
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

from . import orchard_fixed_world_mobile as fixed
from . import orchard_four_wheel_brake as brake
from . import orchard_station_qualification as trial
from . import orchard_station_reissue as reissue
from .approach_capture import fingerprints, require_hashes
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid
from .orchard_mobile_scout import xy_yaw
from .terminal_stop import HEADING_RAD, POSITION_M, pose_error


REVISION = "bounded-command-free-rest-v86"
WAIT_SIM_S, WAIT_WALL_S = 4.0, 9.0
MAX_EXTENSION_DRIFT_M = .015


def freeze(old, root):
    files = [old/name for name in ("geometry.json", "arm_predicted.json", "verified_stops.json", "arm_actual.json")]
    g, arm, stops, checked = map(read, files)
    for d in (g, arm, stops, checked):
        require_hashes(d["inputs"])
        if d["schema"]!=trial.SCHEMA:
            raise ValueError("Only the registered station study can be reissued")
    choice = next(row["station"] for row in arm["rows"] if row["planned"])
    observed = [r for r in stops["runs"] if r["station"]==choice]
    if (g.get("rest_revision") or stops["stable_repeats"] or
            {r["repeat"] for r in observed} != set(trial.REPEATS) or not all(r["rest"] for r in observed) or
            sum(r["passed"] for r in observed)!=1 or not any(r["station"]==choice and r["planned"] for r in checked["rows"])):
        raise ValueError("This diagnostic requires two reached arrivals, one late stop and one certified stable pose")
    sources = g["inputs"] | arm["inputs"] | stops["inputs"] | checked["inputs"] | fingerprints(
        [*files,Path(__file__),Path(fixed.__file__)])
    root.mkdir(parents=True,exist_ok=False)
    save(root/"geometry.json",g | dict(rest_revision=REVISION,rest_seconds=WAIT_SIM_S,
         study_station=choice,inputs=sources,scope="Repeat the selected previously arrived arm-eligible station. "
         "Vary only the command-free qualification window after the original arrival gates."))
    save(root/"arm_predicted.json",arm | dict(inputs=sources | fingerprints([root/"geometry.json"])))


def within(row, pose, initial, allowed):
    if (not all(map(math.isfinite, (*row["pose"],*row["measured_twist"]))) or
            row["permitted"] or row["drive_command"] != [0.,0.]):
        return False
    *xy,yaw = xy_yaw(row["pose"])
    p,a = pose_error(xy,yaw,pose)
    return (p<=POSITION_M and a<=HEADING_RAD and math.dist(xy,initial[:2])<=MAX_EXTENSION_DRIFT_M and
            allowed([*xy,yaw]))


def qualifying_window(history):
    if not history:
        return None,None
    last = history[-1]
    split = last["sim_time_sec"]-trial.WINDOW_S
    before = [r for r in history if r["sim_time_sec"] <= split]
    if not before:
        return None,None
    first = before[-1]
    interval = dict(first_s=first["sim_time_sec"],last_s=last["sim_time_sec"],
                    start_pose=first["pose"],end_pose=last["pose"])
    proof = trial.settled(history,interval)
    return (interval,proof) if proof and proof["passed"] else (None,None)


def rest(self, goal, position):
    import rclpy

    bridge = self.bridge
    base,clock = bridge.sample()
    if base is None or clock <= 0:
        raise RuntimeError("Wait requires fresh independent chassis feedback")
    info = self.manifest["mobile_research"]["map"]
    grid = Grid.read(Path(info["research_yaml"]))
    hull = footprint_rectangle(info["footprint"],pad=.045)
    allowed = lambda p:grid.covers_footprint(p,hull)
    opened = base.stamp_ns*1e-9
    epoch = time.monotonic()
    history = []
    with (self.output/"nav_truth.jsonl").open() as source:
        while time.monotonic()-epoch<=WAIT_WALL_S:
            raw = source.readline()
            if raw:
                row = json.loads(raw)
                stamp = row["sim_time_sec"]
                if stamp < opened:
                    continue
                if stamp-opened > WAIT_SIM_S:
                    break
                if not within(row,goal,position,allowed):
                    raise RuntimeError("Unrestrained vehicle left the original pose, drift or contact-map envelope")
                if history and stamp-history[-1]["sim_time_sec"]>.19:
                    raise RuntimeError("No continuous independent body pose feedback during the wait")
                history.append(row)
                interval,evidence = qualifying_window(history)
                if interval is not None:
                    self.event("adaptive_station_rest", wait_s=stamp-opened, threshold_s=trial.WINDOW_S,
                               start_of_wait_s=opened, evidence=evidence)
                    return interval
                continue
            _,clock = bridge.sample()
            if clock*1e-9-opened>WAIT_SIM_S+.15:
                break
            rclpy.spin_once(self.navigator,timeout_sec=.07)
    raise RuntimeError("No sustained unrestrained stop within the registered waiting budget")


def measured_hold(self):
    from .mobile_trial import activate_navigation

    pose = self.manifest["mobile_research"]
    arm = self.harvester
    activate_navigation(self.navigator,self.event)
    self.navigator.wait_ready(timeout=75.)
    origin = arm.wait_observation()["base_in_world"]
    if not all(map(math.isfinite, origin)) or math.dist(origin[:2], pose["start"][:2])>.12:
        raise RuntimeError("Unexpected simulator start")
    self.report.update(executed=True,status="station_driving",initial_observed_base=origin,harvested=[])
    arm.transit_hold(True)
    stopped = self.arrived(trial.PHASE,pose["park"],origin)
    history = rest(self,pose["park"],stopped)
    self.event("unrestrained_station_window",**history)
    self.report.update(status="station_motion_recorded",settled_pose=history["end_pose"])


def qualifying_arrival(original):
    def after(self,name,target,previous,**options):
        pose = original(self,name,target,previous,**options)
        if name != trial.PHASE:
            return pose
        report = rest(self,target,pose)
        self.event("fixed_world_station_rechecked",phase=name,interval=report)
        return report["end_pose"]

    return after


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker","full-freeze","full-record"))
    for key in ("old","root"):
        parser.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=key=="root")
    parser.add_argument("--repeat",choices=trial.REPEATS)
    parser.add_argument("--run")
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command=="record":
        if read(a.root/"geometry.json").get("rest_revision")!=REVISION:
            raise ValueError("Stop qualifier is not registered")
        with patch.object(trial,"__spec__",__spec__),patch.object(trial,"DRIVEN_LIMIT",1):
            trial.record(a.root)
    elif a.command=="full-freeze":
        if read(a.old/"geometry.json").get("rest_revision")!=REVISION:
            raise ValueError("Use the recorded adaptive-rest protocol")
        fixed.freeze(a.old,a.root)
    elif a.command=="full-record":
        with patch.object(brake,"__spec__",__spec__):
            brake.record(a.root)
    elif a.run is not None:
        with patch.object(fixed,"arrival",qualifying_arrival):
            fixed.worker(a.root,a.run)
    else:
        with patch.object(trial,"measured_hold",measured_hold):
            reissue.worker(a.root,a.repeat)
