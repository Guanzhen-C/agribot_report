"""Wait for stationary feedback before requesting the unchanged Gazebo parking fixture."""

import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import full_orchard_collect as collect, full_orchard_retimed_campaign as campaign
from . import full_orchard_retimed_final as route
from . import orchard_mobile_reserved_parking as fixture
from .approach_capture import fingerprints


HOLD_S = .65
MAX_SENSOR_GAP_S = .18
MAX_PLANAR_M = .0045
MAX_BODY_ROT_RAD = .009
WAIT_WALL_S = 12.


class StillWindow:
    def __init__(self):
        self.first = self.last = self.position = self.orientation = None

    def add(self, sample):
        t, v, w = (sample[k] for k in ("stamp","base_speed","base_yaw_rate"))
        pose = np.asarray(sample["base_in_world"])
        if (pose.shape != (7,) or not np.isfinite([t,v,w,*pose]).all() or not 0. <= v <= .022 or abs(w) > .027
                or abs(np.linalg.norm(pose[3:])-1.) > 1.e-4):
            self.__init__()
            return False
        if t == self.last:
            return False
        rotation = Rotation.from_quat(pose[3:])
        if (self.last is None or not 0. < t-self.last <= MAX_SENSOR_GAP_S
                or math.dist(self.position[:2],pose[:2]) > MAX_PLANAR_M
                or (rotation*self.orientation.inv()).magnitude() > MAX_BODY_ROT_RAD):
            self.first, self.position, self.orientation = t, pose[:3], rotation
        self.last = t
        return t-self.first >= HOLD_S


def wait_still(arm, deadline):
    import rclpy

    window = StillWindow()
    while time.monotonic() < deadline:
        rclpy.spin_once(arm,timeout_sec=.025)
        if arm.observation is None or time.monotonic()-arm.received > MAX_SENSOR_GAP_S:
            window = StillWindow()
            continue
        if window.add(arm.observation):
            return arm.observation
    raise RuntimeError("No sustained fresh stationary evidence before the original parking clamp")


def guarded_capture(original, plan, wood, output, fixed_plugin, brake_plugin):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN,"1"):
        raise RuntimeError("Use only the private orchard fixture")
    lock, checked, write = fixture.fixed, collect.checked_park, collect.save

    def parked(engine, mission, goal, review):
        if goal is not None and not mission.harvester.parking_engaged:
            if mission.bridge.allowed or mission.harvester.transit_status is not True:
                raise RuntimeError("Never wait for a parking fixture while vehicle or arm motion is authorized")
            sample = wait_still(mission.harvester, time.monotonic()+WAIT_WALL_S)
            mission.event("collection_sustained_stop", speed_mps=sample["base_speed"], yaw_rate_radps=sample["base_yaw_rate"],
                          hold_s=HOLD_S)
        return checked(engine,mission,goal,review)

    def engage(arm, active):
        if not active:
            return lock(arm,active)
        end = time.monotonic()+WAIT_WALL_S
        refreshed = False
        while time.monotonic() < end:
            try:
                return lock(arm,True)
            except RuntimeError as error:
                if str(error) != "Vehicle is moving" or arm.parking_engaged or arm.transit_status is not True:
                    raise
                arm.event("parking_clamp_refused_motion", retried=refreshed)
                wait_still(arm,end)
                refreshed = True
        raise RuntimeError("The unchanged Gazebo parking clamp did not confirm a settled stop")

    def save(path, data):
        if path == output/"capture_protocol.json":
            data = data | dict(inputs=data["inputs"]|fingerprints([Path(__file__)]),
                sustained_stop=dict(hold_s=HOLD_S,max_yaw_rate_radps=.027,max_speed_mps=.022))
        return write(path,data)

    with (patch.object(fixture,"fixed",engage), patch.object(collect,"checked_park",parked),
          patch.object(collect,"save",save)):
        return original(plan,wood,output,fixed_plugin,brake_plugin)


def main():
    isolated, original = campaign.isolated_command, route.run_capture

    def launch(module, domain, options):
        if module != "full_orchard_retimed_final" or domain != 94:
            raise ValueError("Only the signed software-only replay may be spawned")
        return isolated("full_orchard_settled_replay",domain,options)

    with (patch.object(campaign,"isolated_command",launch),
          patch.object(route,"run_capture",lambda *a:guarded_capture(original,*a))):
        route.main()


if __name__ == "__main__":
    main()
