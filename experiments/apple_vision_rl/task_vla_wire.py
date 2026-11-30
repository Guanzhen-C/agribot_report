"""Action and observation contract for the full Lite6 SmolVLA rollout."""

from enum import IntEnum
import xml.etree.ElementTree as ET

import numpy as np

from vla_wire import views


class Action(IntEnum):
    LEFT = 0
    RIGHT = 1
    ADVANCE = 2
    SELECT_LEFT = 3
    SELECT_RIGHT = 4
    PREGRASP = 5
    CLOSE = 6
    DETACH = 7
    RETREAT = 8
    MOVE_TO_TRAY = 9
    RELEASE = 10
    STOW = 11
    FINISH = 12


INSTRUCTIONS = {side: f"Pick the {side} apple by its stem. Put it in the tray and stow the arm."
                for side in ("left", "right")}
ANNOTATED_INSTRUCTION = "Pick the annotated apple by its stem. Put it in the tray and stow the arm."
ALLOWED = {
    "unselected": (Action.SELECT_LEFT, Action.SELECT_RIGHT),
    "selected": (Action.PREGRASP,),
    "pregrasp": (Action.LEFT, Action.RIGHT, Action.ADVANCE),
    "at_stem": (Action.CLOSE,),
    "contact": (Action.DETACH,),
    "attached": (Action.RETREAT,),
    "clear": (Action.MOVE_TO_TRAY,),
    "over_tray": (Action.RELEASE,),
    "deposited": (Action.STOW,),
    "stowed": (Action.FINISH,),
}
CAPTURE_SCHEMA = "lite6-full-apple-task-v1"
ANNOTATED_CAPTURE_SCHEMA = "lite6-annotated-apple-teacher-v1"
SCHEMA = "lite6-full-apple-task-feedback-v3"
VISUAL_SCHEMA = "lite6-full-apple-task-feedback-v4"
RESEARCH_SCHEMA = "lite6-full-apple-task-relative-feedback-v5"
RAW_STATE_DIM = 24
STATE_DIM = RAW_STATE_DIM+2
STATE_DIMS = {SCHEMA: STATE_DIM, VISUAL_SCHEMA: STATE_DIM+2, RESEARCH_SCHEMA: STATE_DIM+4}
VIEW_SHAPE = (3, 3, 256, 256)
OVERVIEW_POSE = (.12, -.18, .75, 0., .21, 1.17)
OVERVIEW_FOV = 1.25


def mount_overview(base_link, camera_pose=OVERVIEW_POSE, *, depth=False):
    sensor = ET.fromstring("""<sensor name="apple_task_overview" type="camera">
      <pose/><always_on>true</always_on><update_rate>12</update_rate><visualize>false</visualize>
      <camera><horizontal_fov/><image><width>640</width><height>480</height>
      <format>R8G8B8</format></image><clip><near>0.04</near><far>15.0</far></clip></camera>
      <plugin name="apple_task_overview_camera" filename="libgazebo_ros_camera.so">
        <ros><namespace>/apple_rl</namespace></ros><camera_name>overview</camera_name>
        <frame_name>apple_task_overview_optical</frame_name></plugin></sensor>""")
    sensor.find("pose").text = " ".join(map(str, camera_pose))
    sensor.find("camera/horizontal_fov").text = str(OVERVIEW_FOV)
    if depth:
        sensor.set("type", "depth")
        for tag, limit in (("min_depth", "0.04"), ("max_depth", "3.0")):
            ET.SubElement(sensor.find("plugin"), tag).text = limit
    base_link.append(sensor)


def task_views(wrist_rgb, wrist_depth, overview_rgb):
    if overview_rgb.shape != (480, 640, 3):
        raise ValueError("Expected a 640x480 overview image")
    rows = np.arange(256)*480//256
    cols = np.arange(256)*640//256
    overview = overview_rgb[rows[:, None], cols].transpose(2, 0, 1)
    return np.concatenate((views(wrist_rgb, wrist_depth, require_stem=False), overview[None]))


def check_action(phase, action):
    if action not in ALLOWED.get(phase, ()):
        raise RuntimeError(f"Action {action.name} was rejected by the {phase} safety guard")


class GripFeedback:
    """Latch confirmed contact and measure travel from the post-grip TCP pose."""

    def __init__(self):
        self.confirmed = False
        self.anchor = None

    def completed(self, action):
        if action == Action.CLOSE:
            self.confirmed = True
            self.anchor = None
        elif action == Action.RELEASE:
            self.confirmed = False

    def encode(self, raw):
        raw = np.asarray(raw, np.float32)
        if raw.shape != (RAW_STATE_DIM,) or not np.isfinite(raw).all():
            raise ValueError("Invalid whole-task arm feedback")
        features = raw.copy()
        # Joint angles identify posture, but the same TCP pose can use another IK branch.
        features[8:20] *= .4
        features[20:24] *= 2.
        features[22] *= 2.  # Verified transfer from the tree fixture to the held object.
        origin = raw[2:5]
        if self.confirmed and self.anchor is None:
            self.anchor = origin.copy()
        travel = 0. if self.anchor is None else min(2.5, np.linalg.norm(origin-self.anchor)/.20)
        return np.asarray([*features, 2.*float(self.confirmed), travel], np.float32)


def visual_feedback(images, state):
    """Describe the slender near-depth band without selecting a robot action."""
    images = images.copy()
    mask = images[1, 0] != 0
    widths = mask.sum(axis=1)
    rows = (widths >= 3) & (widths <= 45) & (np.arange(VIEW_SHAPE[-2]) >= 80)
    _, columns = np.nonzero(mask & rows[:, None])
    if np.count_nonzero(rows) >= 25 and np.ptp(np.quantile(columns, [.1, .9])) <= 36.:
        lateral = (float(np.median(columns))-128.)/48.
        coverage = float(rows.sum())/176.
        images[1, :, ~rows, :] = 0
    else:
        lateral, coverage = 0., 0.
    return images, np.asarray([*state, lateral, coverage], np.float32)


def encode_feedback(raw, images, feedback, schema, *, transit_reference=None):
    state = feedback.encode(raw)
    if schema == SCHEMA:
        return images, state
    images, state = visual_feedback(images, state)
    if schema == RESEARCH_SCHEMA:
        # Describe the actual arm posture and displacement, without exposing the guard phase.
        stow = np.asarray([0., 0., 1.57, 0., 0., 0.] if transit_reference is None else transit_reference)
        if stow.shape != (6,) or not np.isfinite(stow).all():
            raise ValueError("Invalid measured controller transit reference")
        relative = np.asarray(raw[8:20])-np.r_[np.sin(stow), np.cos(stow)]
        stow_distance = 2.5*min(1., np.linalg.norm(relative)/.35)
        grip_travel = min(3., 4.*state[STATE_DIM-1])
        state[2:20] *= .25
        state[-2] *= 2.5
        state = np.asarray([*state, stow_distance, grip_travel], np.float32)
    return images, state
