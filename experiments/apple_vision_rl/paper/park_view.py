"""Local stationary camera ablation, with synchronized SDF and decoder calibration."""

import math


def orient_private_camera(vehicle, manifest, yaw):
    if not math.isfinite(yaw) or abs(yaw) > 1.25:
        raise ValueError("Out-of-range diagnostic camera orientation")
    mount = vehicle.find("link[@name='base_link']/sensor[@name='apple_task_overview']/pose")
    prior = list(manifest["task_overview_pose"])
    if (mount is None or len(prior) != 6 or
            list(map(float, mount.text.split())) != prior):
        raise ValueError("The private camera pose and its calibration already differ")
    selected = [*prior[:5], yaw]
    mount.text = " ".join(map(str, selected))
    manifest["task_overview_pose"] = selected
    manifest["research_camera_ablation"] = dict(original_pose=prior, diagnostic_pose=selected,
                                             scope="stationary Gazebo only; no deployed camera or pan actuator")
