"""Fix the Gazebo camera plugin layout in the signed, unlaunched paired capture."""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_wrist_pair_capture as capture
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


REVISION = "gazebo-camera-name-at-plugin-level-v87"


def freeze(old,root):
    reg=old/"protocol.json"
    cfg=read(reg)
    if cfg["schema"]!=capture.SCHEMA or cfg.get("pair_reissue"):
        raise ValueError("Expected the signed original paired sensor experiment")
    signed=cfg["inputs"] | fingerprints([reg,Path(__file__)])
    for job in cfg["jobs"]:
        prev=old/job["id"]
        receipt,log=prev.with_suffix(".json"),prev.with_suffix(".log")
        status=read(receipt)
        if (status["returncode"]==0 or (prev/"gazebo.log").exists() or status["input"]!=job or
                'plugin.find("ros/camera_name").text' not in log.read_text()):
            raise ValueError("Reissue only the original scene preparation failure prior to physics")
        signed |= status["inputs"] | fingerprints([receipt])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg | dict(inputs=signed,pair_reissue=REVISION,unlaunched=str(old)))


def camera(path,calibration):
    if path.is_symlink():
        raise ValueError("Only the generated simulation world can be instrumented")
    doc=ET.parse(path)
    link=doc.find("world/model[@name='hil_ackermann']/link[@name='manipulator_gripper_shell']")
    standard=link.find("sensor[@name='apple_rl_wrist']")
    other=deepcopy(standard)
    y,pitch,yaw=calibration
    if abs(y)>.004 or max(abs(pitch),abs(yaw))>.030:
        raise ValueError("Camera offset exceeds the registered acquisition envelope")
    parts=np.asarray([float(v) for v in standard.findtext("pose").split()])
    parent=Rotation.from_euler("xyz",parts[3:])
    xyz=parts[:3]+parent.apply([0.,y,0.])
    rpy=(parent*Rotation.from_euler("yz",[pitch,yaw])).as_euler("xyz")
    other.set("name","apple_rl_wrist_training_pair")
    other.find("pose").text=" ".join(map(str,[*xyz,*rpy]))
    other.find("update_rate").text="20"
    plugin=other.find("plugin")
    plugin.set("name","apple_rl_wrist_training_pair_camera")
    plugin.find("camera_name").text="wrist_training_pair"
    plugin.find("frame_name").text="apple_rl_wrist_training_pair_optical"
    link.append(other)
    doc.write(path,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker"))
    for key in ("old","root","output"):
        p.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=key=="root")
    p.add_argument("--job")
    a=p.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command=="record":
        if read(a.root/"protocol.json").get("pair_reissue")!=REVISION:
            raise ValueError("Not the registered same-roster reissue")
        with patch.object(capture,"__spec__",__spec__):
            capture.record(a.root)
    else:
        with patch.object(capture,"second_camera",camera):
            capture.worker(a.root,a.job,a.output)
