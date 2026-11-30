"""Qualify an in-place, collision-checked stem twist on the original parked arm."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_physical_pick as pilot
from .approach_capture import fingerprints, require_hashes


ANGLE_RAD = .30
MAX_TIP_DRIFT_M = .0025
MAX_ORIENTATION_ERROR_RAD = .033


def twist_rotation(current_quaternion, stem_axis, angle):
    axis = np.asarray(stem_axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1.) > .01:
        raise ValueError("Use the original unit stem axis")
    if abs(angle) != ANGLE_RAD:
        raise ValueError("Use the preregistered expert twist magnitude")
    return (Rotation.from_rotvec(angle*axis) * Rotation.from_quat(current_quaternion)).as_quat()


class TwistTraction:
    def __init__(self, arm, plant):
        self.arm, self.plant = arm, plant
        self.original_cartesian = arm.cartesian
        self.axis = None

    def displacement(self, axis, direction, mode):
        if mode != "fixed_tcp_stem_twist" or self.axis is not None:
            raise ValueError("Only one registered twist may replace the expert traction step")
        self.axis = np.asarray(axis)
        return np.zeros(3)

    def cartesian(self, start, target):
        if self.axis is None:
            return self.original_cartesian(start, target)
        from agribot_hil_apple.harvest import pose

        axis, self.axis = self.axis, None
        tip = self.arm.fk()
        xyz = np.array([tip.position.x, tip.position.y, tip.position.z])
        current = [tip.orientation.x, tip.orientation.y, tip.orientation.z, tip.orientation.w]
        candidates, failures = [], []
        for angle in (ANGLE_RAD, -ANGLE_RAD):
            orientation = twist_rotation(current, axis, angle)
            try:
                chain = self.original_cartesian(start, pose(xyz, orientation))
                points = np.asarray([p.positions for p in chain.points])
                if len(points) < 2 or points.shape[1] != 6:
                    raise RuntimeError("Native interpolation did not generate an arm trajectory")
                poses = [self.plant.pose(q) for q in points]
                drift = max(float(np.linalg.norm(p-xyz)) for p, _ in poses)
                angular_error = float((poses[-1][1].inv()*Rotation.from_quat(orientation)).magnitude())
                if drift > MAX_TIP_DRIFT_M or angular_error > MAX_ORIENTATION_ERROR_RAD:
                    raise RuntimeError(f"Native FK failed the twist envelope: {drift:.5f} m, {angular_error:.4f} rad")
                travel = float(np.abs(np.diff(points, axis=0)).sum())
                candidates.append((travel, angle, drift, angular_error, chain))
            except RuntimeError as error:
                failures.append(dict(angle_rad=angle, reason=str(error)))
        if not candidates:
            self.arm.event("expert_stem_twist_refused", rejections=failures)
            raise RuntimeError("Both twist directions were refused by collision/FK checks")
        _, angle, drift, error, chosen = min(candidates, key=lambda row: row[0])
        self.arm.event("expert_stem_twist_checked", angle_rad=angle, tip_drift_m=drift, endpoint_error_rad=error,
                       candidate_count=len(candidates), rejections=failures)
        return chosen


def run(reference, bench, output):
    original_pick, original_teacher = pilot.run_pick, pilot.teacher_class
    sources = fingerprints([Path(__file__), Path(pilot.__file__), reference, bench])

    def teacher(engine, plant):
        class MountedTeacher(original_teacher(engine, plant)):
            twist_plant = plant

        return MountedTeacher

    def pick(arm, model, trace, angles, depth, mode):
        twist = TwistTraction(arm, arm.twist_plant)
        with patch.object(arm, "cartesian", twist.cartesian), patch.object(pilot, "traction_displacement", twist.displacement):
            return original_pick(arm, model, trace, angles, depth, mode)

    with patch.object(pilot, "run_pick", pick), patch.object(pilot, "teacher_class", teacher):
        pilot.run(reference, bench, output, "fixed_tcp_stem_twist")
    require_hashes(sources)
    result = pilot.read(output/"physical_pick.json")
    with (output/"twist_verified.json").open("x") as stream:
        json.dump(dict(inputs=sources | fingerprints([output/"physical_pick.json"]), site=result["site"],
                       angle_rad=ANGLE_RAD, break_event=result["break_event"],
                       custody_witnesses=len(result["tray_positions"]), scope="Parked teacher diagnostic only."),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "bench", "output"):
        parser.add_argument("--"+option, type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    run(args.reference, args.bench, args.output)
