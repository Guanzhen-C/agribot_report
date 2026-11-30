"""Cancel a missed optional park before the private collector circles for it."""

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

from scipy.spatial.transform import Rotation

from . import full_orchard_braked_capture as braked, full_orchard_collect as collect
from .approach_capture import fingerprints
from .joint_stations import WOOD_BAND, read
from .mobile_map import Grid


ENTER_M = .29
GUARD_LIMIT_M = .35
RETREAT_M = .065
PROGRESS_M = .025
DWELL_SEC = 6.
MAX_ODOM_AGE_SEC = .5
MAX_SAMPLE_GAP_SEC = 1.2


class TerminalApproach:
    """Use fused pose only to request cancellation, never to verify arrival."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.best = self.progress = self.stamp = None

    def observe(self, now, distance, yaw_error, at_final, xy_tolerance, yaw_tolerance):
        if (not at_final or not all(map(math.isfinite, (now, distance, yaw_error))) or
                not 0. <= distance <= GUARD_LIMIT_M or not 0. <= yaw_error <= .30 or
                (distance <= xy_tolerance and yaw_error <= yaw_tolerance)):
            self.reset()
            return None
        if self.stamp is not None and not 0. < now-self.stamp <= MAX_SAMPLE_GAP_SEC:
            self.reset()
        self.stamp = now
        if self.best is None:
            if distance <= ENTER_M:
                self.best, self.progress = distance, now
            return None
        if distance < self.best-PROGRESS_M:
            self.best, self.progress = distance, now
        if distance >= self.best+RETREAT_M:
            return "retreat_within_optional_park"
        if now-self.progress >= DWELL_SEC:
            return "no_progress_within_optional_park"
        return None


class CancellationUnconfirmed(Exception):
    """Do not replan or resume if the old controller might still be active."""


def cancellation_confirmed(response, goal, terminal_status, canceled_status, active):
    target_id = list(goal.goal_id.uuid)
    return (active is None and terminal_status == canceled_status and
            any(list(row.goal_id.uuid) == target_id for row in response.goals_canceling))


def add_monitor(navigator):
    class GuardedNavigator(navigator):
        def follow(self, path, timeout=900.):
            from action_msgs.msg import GoalStatus

            park = getattr(self, "optional_stop", None)
            if park is None or not self.route_points or tuple(park) != tuple(self.route_points[-1]):
                return super().follow(path, timeout=timeout)
            xy_tolerance, yaw_tolerance = self.collection_stop_tolerances
            window, requested = TerminalApproach(), None

            def monitor():
                nonlocal requested
                goal = self.active_goal
                if (goal is None or requested is not None or self.pose is None or not self.ready or
                        time.monotonic()-self.last_pose_receipt > MAX_ODOM_AGE_SEC):
                    window.reset()
                    return
                p = self.pose.pose.pose
                q = [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                if not .99 <= math.hypot(*q) <= 1.01:
                    window.reset()
                    return
                yaw = float(Rotation.from_quat(q).as_euler("xyz")[2])
                now = self.get_clock().now().nanoseconds/1e9
                distance = math.hypot(park[0]-p.position.x, park[1]-p.position.y)
                angle = abs(math.remainder(yaw-park[2], math.tau))
                final = self.route_index == len(self.route_points)-1
                reason = window.observe(now, distance, angle, final, xy_tolerance, yaw_tolerance)
                if reason:
                    requested = (goal, goal.cancel_goal_async(),
                                 dict(reason=reason, requested_pose=park, odom=[p.position.x,p.position.y,yaw],
                                      xy_error_m=distance, yaw_error_rad=angle, trigger_sim_sec=now))

            timer = self.create_timer(.20, monitor)
            try:
                return super().follow(path, timeout=timeout)
            except (RuntimeError, TimeoutError, collect.OptionalStopUnreached) as error:
                if requested is None:
                    raise
                goal, future, witness = requested
                try:
                    response = self.wait(future, 5.)
                    status = self.wait(goal.get_result_async(), 5.).status
                except (RuntimeError, TimeoutError) as wait_error:
                    raise CancellationUnconfirmed("Optional stop cancellation was not confirmed") from wait_error
                if not cancellation_confirmed(response, goal, status, GoalStatus.STATUS_CANCELED, self.active_goal):
                    raise CancellationUnconfirmed("Optional stop cancellation did not retire the same goal") from error
                self.stop()
                self.collection_stop_event(**witness)
                raise collect.OptionalStopUnreached(witness["reason"]) from error
            finally:
                self.destroy_timer(timer)

    return GuardedNavigator


def run(plan, wood, output, fixed_plugin, brake_plugin):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("Terminal cancellation is restricted to the private software collector")
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    grid = Grid.read(Path(spec["full_map"]))
    mesh = read(wood)
    pixels, *_ = grid.collision_projection(mesh["vertices_in_world"], mesh["triangles"], WOOD_BAND)
    low_wood = replace(grid, pixels=pixels)
    create, drive, leave, save = collect.route_navigator, collect.collect_route, collect.can_leave_optional_stop, collect.save
    pins = fingerprints([Path(__file__)])

    def witness_drive(engine, mission, *args, **kwargs):
        manifest, nav = mission.manifest, mission.navigator
        nav.collection_stop_tolerances = (manifest["pickup_position_tolerance_m"], manifest["pickup_yaw_tolerance_rad"])
        nav.collection_stop_event = lambda **row: mission.event("collection_terminal_cancel_confirmed", **row)
        return drive(engine, mission, *args, **kwargs)

    def clear_to_continue(observation, goal, grid, footprint):
        if not leave(observation, goal, grid, footprint):
            return False
        base = observation["base_in_world"]
        yaw = float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])
        return low_wood.covers_footprint([*base[:2], yaw], footprint)

    def save_policy(path, value):
        if path == output/"capture_protocol.json":
            value = value | dict(inputs=value["inputs"] | pins,
                                 terminal_guard="cancel-only-after-final-via-and-close-miss; require settled clear stop")
        return save(path, value)

    with (patch.object(collect, "route_navigator", lambda base, slow: add_monitor(create(base, slow))),
          patch.object(collect, "collect_route", witness_drive),
          patch.object(collect, "can_leave_optional_stop", clear_to_continue),
          patch.object(collect, "save", save_policy)):
        braked.run(plan, wood, output, fixed_plugin, brake_plugin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "wood", "output", "fixed-plugin", "brake-plugin"):
        parser.add_argument("--"+key, type=lambda p: Path(p).resolve(), required=True)
    a = parser.parse_args()
    run(a.plan, a.wood, a.output, a.fixed_plugin, a.brake_plugin)
