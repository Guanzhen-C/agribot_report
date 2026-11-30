"""Generate independent IK branches for the same useful camera viewpoint."""

from itertools import product
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation


def branch_goals(plant, approach, rotation, measured):
    """Sample geometric seeds from the target bearing and current joint state."""
    bearing = math.atan2(approach[1], approach[0])
    rolls = (-math.pi, math.pi)
    opposite = (bearing - math.pi, bearing + math.pi)
    seeds = [np.array([yaw, -1.4, math.pi / 2, roll, math.pi / 2, roll])
             for yaw, roll in product(opposite, rolls)]
    seeds.extend((measured, np.zeros(6), np.array([bearing, 0., math.pi / 2, -math.pi, 0., 0.])))
    attitude = Rotation.from_quat(rotation)
    goals = []
    for seed in seeds:
        try:
            goal = plant.solve(approach, attitude, np.clip(seed, plant.lower + 1.e-5, plant.upper - 1.e-5))
        except RuntimeError:
            continue
        if np.isfinite(goal).all() and all(np.max(np.abs(goal - previous)) > .04 for previous in goals):
            goals.append(goal)
    return goals


def failed_exit_lanes(archives):
    """Load stopped exits from previous Gazebo runs on the same registered scene."""
    refused = []
    for archive in archives:
        result = json.loads((archive / "result.json").read_text())
        plan = json.loads((archive / "mobile_plan.json").read_text())
        drive = json.loads((archive / "drive_exit_odometry.json").read_text())
        error = result.get("error") or ""
        if (result.get("physical_can") is not False or not drive["samples"] or drive["trunk_contacts"]
                or not any(reason in error for reason in ("protected map clearance", "certified forward arc"))):
            continue
        for line in (archive / "deepseek_agent.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("tool") != "drive_egress":
                continue
            choices = row.get("observation", {}).get("exit_routes", [])
            for card in choices:
                if card["id"] == row["value"]:
                    refused.append(dict(site=plan["registered_station"], park=plan["route"]["pose"],
                                        direction=card.get("direction", "reverse"),
                                        curvature=card["curvature_m_inv"], reason=error))
    return refused
