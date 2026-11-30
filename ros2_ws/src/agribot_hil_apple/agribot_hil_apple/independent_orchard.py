"""Run the pre-HIL ranked RGB-D experiment at the latest RViz route endpoint."""

import json
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .harvest import FINGERS, JOINTS, STOW, resample
from .orbot import OrBotHarvester, in_robot_tray


def grip_end(trace, grip):
    """Accept only complete, matching physics events after the established grip."""
    if not grip:
        return None
    try:
        with trace.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                stamp = row.get("sim_s")
                if (row.get("fruit") == grip["fruit"] and row.get("event") in ("grip_slipped", "opened_grip")
                        and isinstance(stamp, (int, float)) and math.isfinite(stamp) and stamp > grip["sim_s"]):
                    return row
    except OSError:
        pass  # Unavailable evidence is not evidence that the gripper is empty.
    return None


class IndependentOrchardHarvester(OrBotHarvester):
    def parking_fixture(self, engage):
        from experiments.apple_vision_rl.paper.orchard_mobile_reserved_parking import fixed

        fixed(self, engage)

    def strict_cartesian(self, start, target):
        return self.cartesian(start, target)

    def forecast_transfer(self, joints, body, point, axis, approach):
        from tray_transfer import forecast_transfer

        return forecast_transfer(self.plant, joints, body, point, axis, approach)

    def remember_ranked_pregrasp(self, point, orientation, path):
        self._ranked_pregrasp = (np.asarray(point), np.asarray(orientation), path)

    def take_ranked_pregrasp(self, point, orientation):
        checked, self._ranked_pregrasp = self._ranked_pregrasp, None
        if (checked is None or not np.array_equal(checked[0], point) or
                not np.array_equal(checked[1], orientation)):
            raise RuntimeError("No matching checked pregrasp trajectory")
        _, _, path = checked
        self.wait_observation()
        actual = np.array([self.joints[name] for name in JOINTS])
        if not np.isfinite(actual).all() or np.max(np.abs(actual - path.points[0].positions)) >= .012:
            raise RuntimeError("Arm state changed after screening the pregrasp trajectory")
        return path

    def execute(self, trajectory):
        from experiments.apple_vision_rl.paper import orchard_physical_pick as physical

        if list(trajectory.joint_names) != JOINTS:
            raise ValueError("Expected the independent experiment's Lite6 joint order")
        self.wait_observation()
        samples, delays, duration, audit = physical.retime(trajectory, resample, self.plant.pose)
        self.event("continuous_teacher_rate_check", **audit)
        self.send_samples(JOINTS, samples, delays)
        self.wait_joint_goal(dict(zip(JOINTS, samples[-1], strict=True)), duration + .15)

    def set_custody(self, model):
        if model is None:
            self.report.pop("held_fruit", None)
        else:
            self.report["held_fruit"] = model

    def prepare_for_transit(self):
        if self.report.get("held_fruit"):
            raise RuntimeError("Cannot release the base with unverified fruit custody")

        def matches(names, values, tolerance):
            return all(abs(self.joints.get(n, math.inf) - q) < tolerance for n, q in zip(names, values))

        arm_goals, finger_goals = STOW[:len(JOINTS)], STOW[len(JOINTS):]
        self.wait_observation()
        if not matches(JOINTS, arm_goals, .012):
            self.stow()
        if not matches(FINGERS, finger_goals, .0004):
            self.fingers(STOW[-1])
        self.transit_hold(True)
        self.wait_observation()
        if not (matches(JOINTS, arm_goals, .012) and matches(FINGERS, finger_goals, .0004)):
            raise RuntimeError("The arm or the gripper did not remain stowed after engaging the transit restraint")

    def harvest_visible(self, output, environment=None):
        from camera_trial import RANKED_RIGHT_YAW, RANKED_STEM_DROP, trial_profile
        from experiments.orbot_baseline import run as experiment

        output.mkdir(parents=True, exist_ok=False)
        metrics = {"phase": "startup", "wrist": [], "selectable_fruit_source": "live RGB-D",
                   "profile": "lite6_slim_stem_jaws_ranked"}
        trace = self.scenario.parent / "stem_trace.jsonl"
        self._ranked_pregrasp = None
        options = SimpleNamespace(output=output, right_yaw=RANKED_RIGHT_YAW, stem_drop_m=RANKED_STEM_DROP,
                                  fruit_fill=True, shadow_fallback=True, rank_angles=True,
                                  adaptive_carry=True, oblique_carry=True, soft_contact=False, diagnose_ik=False)
        try:
            base = self.wait_observation()["base_in_world"]
            metrics["observed_base_in_world"] = base
            self.environment({"base_in_world": base, "fruits": []}, geometry=environment)
            up = Rotation.from_quat(base[3:]).inv().apply([0., 0., 1.])
            self.event("independent_ranked_pick_started", right_yaw_rad=options.right_yaw,
                       stem_drop_m=options.stem_drop_m, max_ranked_executions=1, max_distinct_scouts=3,
                       max_scout_views_per_fruit=2)
            with trial_profile(options, single_ranked_attempt=True, max_scouts=3, max_scout_views=2):
                model = experiment.visual_pick(self, output, trace,
                                               up, metrics, observe_only=False,
                                               selectable=lambda center: not in_robot_tray(center),
                                               custody=self.set_custody, settle_finger_command=True,
                                               screen_loaded_transfer=True)
            self.report["harvested"].append(model)
            self.event("fruit_deposited", model=model, evidence=metrics["tray_after_stow"])
            return model
        except experiment.NoReachableFruit as error:
            metrics.update(phase="no_reachable_fruit", error=str(error))
            self.event("visual_pick_refused", phase=metrics["phase"], reason=str(error))
            return None
        except experiment.NoSafeVisualApproach as error:
            metrics.update(phase="no_safe_visual_approach", error=str(error))
            self.event("visual_pick_refused", phase=metrics["phase"], reason=str(error))
            return None
        except Exception as error:
            metrics["error"] = str(error)
            grip = metrics.get("grip")
            if grip and grip["fruit"] == self.report.get("held_fruit"):
                end = grip_end(trace, grip)
                if end is not None:
                    metrics["custody_end"] = end
                    self.set_custody(None)
                    self.event("fruit_custody_ended_without_verified_deposit", evidence=end)
            raise
        finally:
            (output / "result.json").write_text(json.dumps(metrics, indent=2) + "\n")
