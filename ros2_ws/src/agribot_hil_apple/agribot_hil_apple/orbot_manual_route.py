"""Harvest from a stopped base only after the manual Nav2 route reaches its end."""

import argparse
from pathlib import Path
import sys
import time

from action_msgs.msg import GoalStatus, GoalStatusArray
from action_msgs.srv import CancelGoal
from nav2_msgs.action import FollowWaypoints
import rclpy
from rclpy.utilities import remove_ros_args
from unique_identifier_msgs.msg import UUID

from .independent_orchard import IndependentOrchardHarvester
from .manual_orchard_fruit import LocalFruitActivation
from .manual_orchard_scene import OrchardBranches


# FollowWaypoints owns single-goal child actions. Never arm on a child result.
PRIORITY = {"navigate_to_pose": 0, "navigate_through_poses": 1, "follow_waypoints": 2}
ACTIVE = {GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING}
TERMINAL = {GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED}
MAX_FRUITS_PER_STOP = 3


class RouteArrivals:
    def __init__(self):
        self.latest = {}
        self.root = None
        self.pending = None
        self.version = 0

    def observe(self, source, statuses):
        if not statuses:
            return
        _, newest = max(enumerate(statuses), key=lambda t: (
            t[1].goal_info.stamp.sec, t[1].goal_info.stamp.nanosec, t[0]))
        stamp = newest.goal_info.stamp
        serial = (stamp.sec, stamp.nanosec)
        key = (source, bytes(newest.goal_info.goal_id.uuid))
        status = newest.status
        if status not in ACTIVE and status not in TERMINAL:
            return
        previous = self.latest.get(source)
        if previous is not None:
            old_time, old_key, old_status = previous
            if serial < old_time or (old_key == key and (old_status == status or old_status not in ACTIVE)):
                return
        self.latest[source] = (serial, key, status)
        if status in ACTIVE:
            if self.root != key and (self.root is None or PRIORITY[source] >= PRIORITY[self.root[0]]):
                self.root, self.pending = key, None
                self.version += 1
            return newest
        if self.root == key:
            self.root = None
            if status == GoalStatus.STATUS_SUCCEEDED and previous and previous[2] != GoalStatus.STATUS_CANCELING:
                self.pending = (key, self.version)

    def take(self):
        candidate, self.pending = self.pending, None
        return candidate


class HarvestRouteGuard:
    """Cancel only the new goal if RViz submits a route while the base is parked."""

    def __init__(self, arm, routes):
        self.arm, self.routes = arm, routes
        self.clients = {topic: arm.create_client(CancelGoal, f"/{topic}/_action/cancel_goal")
                        for topic in PRIORITY}
        self.canceled = {}

    def observe(self, source, statuses):
        active = self.routes.observe(source, statuses)
        if self.routes.pending and self.routes.pending[0] == (source, self.canceled.get(source)):
            self.routes.pending = None
        if active is None or active.status == GoalStatus.STATUS_CANCELING:
            return
        if not (self.arm.parking_engaged or self.arm.report.get("held_fruit")):
            return
        goal_info = active.goal_info
        goal_id = bytes(goal_info.goal_id.uuid)
        client = self.clients[source]
        if goal_id == self.canceled.get(source) or not client.service_is_ready():
            return
        client.call_async(CancelGoal.Request(goal_info=goal_info))
        self.canceled[source] = goal_id
        self.arm.event("manual_navigation_canceled_while_harvesting", action=source, goal_id=goal_id.hex())


def waypoints_reached(arm, goal_id):
    service = FollowWaypoints.Impl.GetResultService
    request = service.Request(goal_id=UUID(uuid=list(goal_id)))
    response = arm.call("/follow_waypoints/_action/get_result", service, request, timeout=4.)
    return response.status == GoalStatus.STATUS_SUCCEEDED and not response.result.missed_waypoints


def harvest_stop(arm, mesh, route, version, output):
    harvested = []
    try:
        for i in range(MAX_FRUITS_PER_STOP):
            if route.version != version:
                break
            directory = output / ("pickup" if i == 0 else f"pickup_{i + 1}")
            model = arm.harvest_visible(directory, mesh)
            if model is None:
                break
            if model in harvested or arm.report.get("held_fruit"):
                raise RuntimeError("Previous fruit custody was not completed; stopping this harvest")
            harvested.append(model)
    finally:
        arm.event("manual_stop_harvested", fruit=harvested, count=len(harvested))


def try_pick(arm, branches, fruit_activation, route, key, version, output):
    task = output / f"route_{key[1].hex()}"
    task.mkdir()
    arm.event("manual_route_arrived", action=key[0], goal_id=key[1].hex())
    try:
        if key[0] == "follow_waypoints" and not waypoints_reached(arm, key[1]):
            arm.event("manual_pick_skipped", reason="Nav2 reported one or more missed waypoints")
            return
        base = arm.wait_observation()["base_in_world"]
        if route.version != version:
            arm.event("manual_pick_skipped", reason="A new route was started before the base settled")
            return
        mesh = branches.save_near(base, task / "branches.json")
        arm.parking_fixture(True)
        nearby, activated = fruit_activation.activate_near(arm, base)
        arm.event("orchard_fruit_activated", nearby=nearby, newly_activated=activated)
        if route.version != version:
            arm.event("manual_pick_skipped", reason="A new route was started before pickup")
            return
        arm.transit_hold(False)
        harvest_stop(arm, mesh, route, version, task)
    except (RuntimeError, TimeoutError, ValueError) as error:
        arm.event("manual_pick_failed", reason=str(error))
    finally:
        if arm.parking_engaged and not arm.report.get("held_fruit"):
            try:
                arm.prepare_for_transit()
                arm.parking_fixture(False)
            except (RuntimeError, TimeoutError, ValueError) as error:
                arm.event("manual_pick_recovery_failed", reason=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    branches = OrchardBranches(args.world)
    fruit_activation = LocalFruitActivation(args.world)
    rclpy.init()
    arm = IndependentOrchardHarvester(args.scenario, args.output / "harvest.json", manual_orchard=True)
    routes = RouteArrivals()
    guard = HarvestRouteGuard(arm, routes)
    for topic in PRIORITY:
        arm.create_subscription(GoalStatusArray, f"/{topic}/_action/status",
                                lambda msg, source=topic: guard.observe(source, msg.status_list), 10)
    try:
        arm.event("waiting_for_manual_route")
        while rclpy.ok():
            rclpy.spin_once(arm, timeout_sec=.1)
            if routes.pending is None:
                continue
            # Let parent status arrive before consuming a child result from another DDS topic.
            expires = time.monotonic() + .25
            while rclpy.ok() and time.monotonic() < expires:
                rclpy.spin_once(arm, timeout_sec=.05)
            goal = routes.take()
            if goal is None:
                continue
            if arm.parking_engaged or arm.report.get("held_fruit"):
                arm.event("manual_pick_skipped", reason="The arm has not safely released the previous fruit")
                continue
            try_pick(arm, branches, fruit_activation, routes, *goal, args.output)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        arm.destroy_node()
        rclpy.try_shutdown()
