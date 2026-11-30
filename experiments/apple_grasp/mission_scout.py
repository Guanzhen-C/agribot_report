"""Collision-checked wrist searches when the fixed panorama is occluded."""

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation


SCOUTS = {
    1: ("前方低位", (.18, .04, .57), (.44, .04, .72)),
    2: ("左前方低位", (.20, .15, .57), (.43, .28, .70)),
    3: ("右前方低位", (.20, -.10, .60), (.46, -.24, .74)),
    4: ("前方侧视", (.14, -.14, .64), (.42, .08, .74)),
}


def screened_scans(arm, up, used):
    from experiments.orbot_baseline import run as robot

    start = arm.state()
    scans = {}
    for view_id, (label, eye, aim) in SCOUTS.items():
        if view_id in used:
            continue
        eye = np.asarray(eye)
        forward = np.asarray(aim) - eye
        forward /= np.linalg.norm(forward)
        left = np.cross(up, forward)
        left /= np.linalg.norm(left)
        camera = Rotation.from_matrix(np.column_stack((forward, left, np.cross(forward, left))))
        attitude = camera * robot.WRIST_ROT.inv()
        offset = robot.wrist_camera(arm, np.zeros(3), attitude).origin
        try:
            goal = arm.ik(eye - offset, attitude.as_quat(), start)
            path = arm.plan(start, goal, planning_time=.45, planning_attempts=1, retries=1)
        except (RuntimeError, TimeoutError):
            continue
        scans[view_id] = (label, path)
        if len(scans) >= 2:
            break
    return scans


def scene_fruits(arm):
    from experiments.orbot_baseline import run as robot

    position, attitude = robot.tool_pose(arm)
    camera = robot.wrist_camera(arm, position, attitude)
    shoulder = arm.fk(link="manipulator_link1").position
    shoulder = [shoulder.x, shoulder.y, shoulder.z]
    first, second = [], []
    for found in (first, second):
        rgb, depth, stamp = arm.fresh_wrist()
        found.extend(robot.apples(rgb, depth, camera, far=.55))
    confirmed = []
    for fruit in second:
        reach = np.linalg.norm(fruit.center - shoulder)
        if (fruit.center[0] > .07 and .25 < fruit.center[2] < 1.15 and .13 < reach < .60
                and robot.reacquire(first, fruit.center, maximum=.022) is not None):
            confirmed.append((float(reach), "front", fruit))
    return sorted(confirmed, key=lambda row: row[0]), rgb, camera, stamp


def save_scanned_apples(path, rgb, camera, candidates):
    image = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(image)
    height, width = rgb.shape[:2]
    focal = width / (2 * math.tan(camera.hfov / 2))
    for number, fruit in candidates:
        depth, left, up = camera.rotation.inv().apply(fruit.center - camera.origin)
        if depth <= 0.:
            continue
        x, y = width / 2 - .5 - left * focal / depth, height / 2 - .5 - up * focal / depth
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline="yellow", width=2)
        draw.text((x + 8, y - 6), str(number), fill="yellow")
    image.save(path, quality=86)
