"""The shared training and inference contract for measured Lite6 joint feedback."""

from dataclasses import dataclass
from functools import lru_cache
import json
import xml.etree.ElementTree as ET

import numpy as np

from .continuous_chunk import (MAX_CAMERA_AGE_NS, MAX_JOINT_AGE_NS, MAX_STEREO_SKEW_NS,
                               observation_state, pose_array)
from .continuous_dataset import age_allowed
from .parked_scene import JOINTS


TCP_ONLY = "tcp_only_matched"
TCP_AND_JOINTS = "tcp_and_measured_joints"
MODES = (TCP_ONLY, TCP_AND_JOINTS)
JOINT_INPUT_DIM = 13
PACKET_DIM = 14  # TCP quaternion and jaw (8), then the six arm joints in radians.
TCP_DIM = 7
INPUT_SCHEMA = "lite6-tcp-and-causal-joints-v1"
FEEDBACK_TOLERANCE_RAD = 1.e-5  # Observation encoding only. Never used by actuator validation.


@dataclass(frozen=True)
class JointLayout:
    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def __post_init__(self):
        low, high = np.asarray(self.lower, dtype=float), np.asarray(self.upper, dtype=float)
        if (low.shape != (6,) or high.shape != (6,) or not np.isfinite([low, high]).all() or np.any(high <= low)):
            raise ValueError("The six stock arm limits must be finite and ordered")
        object.__setattr__(self, "lower", tuple(low.tolist()))
        object.__setattr__(self, "upper", tuple(high.tolist()))

    @classmethod
    def from_urdf(cls, path):
        nodes = {node.get("name"): node for node in ET.parse(path).getroot().findall("joint")}
        limits = [nodes[name].find("limit") for name in JOINTS]
        if any(limit is None for limit in limits):
            raise ValueError("No ordered range for one of the stock revolute arm joints")
        return cls(tuple(float(limit.attrib["lower"]) for limit in limits),
                   tuple(float(limit.attrib["upper"]) for limit in limits))

    def document(self):
        return dict(names=list(JOINTS), units="rad", lower=list(self.lower), upper=list(self.upper))

    @classmethod
    def from_document(cls, body):
        if set(body) != {"names", "units", "lower", "upper"} or body["names"] != JOINTS or body["units"] != "rad":
            raise ValueError("The registered joint ordering or units changed")
        return cls(body["lower"], body["upper"])

    def normalize(self, joints):
        values, low, high = (np.asarray(row, dtype=float) for row in (joints, self.lower, self.upper))
        if (values.ndim not in (1, 2) or values.shape[-1] != 6 or not np.isfinite(values).all() or
                np.any(values < low-FEEDBACK_TOLERANCE_RAD) or np.any(values > high+FEEDBACK_TOLERANCE_RAD)):
            raise ValueError("Invalid measured Lite6 joint angles in radians")
        return (2. * (np.clip(values, low, high)-low)/(high-low)-1.).astype(np.float32)


def pack(pose, joints):
    pose = pose_array(pose)
    values = np.asarray(joints, dtype=float)
    if values.shape != (*pose.shape[:-1], 6) or not np.isfinite(values).all():
        raise ValueError("Every TCP observation needs its six actual measured arm joints")
    return np.concatenate((pose, values), axis=-1)


def encoded(packet, layout, mode):
    raw = np.asarray(packet, dtype=float)
    if raw.ndim not in (1, 2) or raw.shape[-1] != PACKET_DIM or mode not in MODES:
        raise ValueError("Use the registered TCP, jaw and six-measured-joint observation packet")
    tcp = observation_state(raw[..., :8])
    joints = layout.normalize(raw[..., 8:])
    return np.concatenate((tcp, joints), axis=-1) if mode == TCP_AND_JOINTS else tcp


def contract(layout, mode):
    if mode not in MODES:
        raise ValueError("Unknown measured-joint ablation")
    return dict(schema=INPUT_SCHEMA,mode=mode,state_dim=JOINT_INPUT_DIM if mode==TCP_AND_JOINTS else TCP_DIM,
                layout=layout.document())


@lru_cache(maxsize=96)
def index_frames(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            t = row["t_ns"]
            if type(t) is not int or t in rows:
                raise ValueError(f"Repeated or invalid recording timestamp in {path}")
            rows[t] = row
    return rows


def recorded_state(window):
    wrist, overview = window.tracks
    if wrist.parent != overview.parent:
        raise ValueError("Cannot join cameras from different takes")
    row = index_frames(wrist.parent/"samples.jsonl").get(window.stamp_ns)
    if (row is None or (row.get("wrist"), row.get("overview")) != (wrist.name, overview.name) or
            not age_allowed(row, "feedback_ns", MAX_JOINT_AGE_NS) or
            not all(age_allowed(row, key, MAX_CAMERA_AGE_NS) for key in ("wrist_ns", "overview_ns")) or
            abs(row["wrist_ns"]-row["overview_ns"]) > MAX_STEREO_SKEW_NS or
            not np.array_equal(pose_array(row["measured"]), window.measured)):
        raise ValueError(f"No causal matched join for this exact image/TCP packet: {wrist}")
    q = np.asarray(row.get("measured_joints"), dtype=float)
    if q.shape != (8,) or not np.isfinite(q).all() or abs(float(q[6:].sum())-window.measured[7]) > 1.e-8:
        raise ValueError(f"No real, complete joint observation (arm and measured jaw) for {wrist}")
    return pack(window.measured, q[:6])


def live_state(stamp, joint_stamp, camera_stamps, pose, measured):
    if (type(stamp) is not int or type(joint_stamp) is not int or
            not 0 < joint_stamp <= stamp or stamp-joint_stamp > MAX_JOINT_AGE_NS or
            len(camera_stamps) != 2 or any(type(t) is not int or not 0 < t <= stamp or
                                          stamp-t > MAX_CAMERA_AGE_NS for t in camera_stamps) or
            abs(camera_stamps[1]-camera_stamps[0]) > MAX_STEREO_SKEW_NS):
        raise ValueError("Old, future or mismatched joint/camera packet")
    q = np.asarray(measured, dtype=float)
    raw = pose_array(pose)
    if raw.shape != (8,) or q.shape != (8,) or not np.isfinite(q).all() or abs(float(q[6:].sum())-raw[7]) > 1.e-8:
        raise ValueError("The live pose and both fingers must come from the same measured joint state")
    return pack(raw, q[:6])
