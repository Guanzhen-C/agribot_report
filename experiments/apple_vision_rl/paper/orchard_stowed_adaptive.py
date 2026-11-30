"""Repeat stationary captures with checked IK-continuous grip and carry alternatives."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..parked_scene import FINGERS, JOINTS
from . import continuous_loaded_carry as loaded, orchard_stowed_collection as batch
from . import orchard_orbit_carry_probe as orbit, orchard_stem_twist_teacher as stem
from .approach_capture import fingerprints, require_hashes
from .continuous_orchard_live import limits as joint_limits
from .joint_stations import read, save


class Twist(stem.TwistTraction):
    def displacement(self, axis, direction, mode):
        result = super().displacement(axis,direction,mode)
        tangent = np.asarray(direction)-np.dot(direction,axis)*axis
        if np.linalg.norm(tangent)<.01:
            raise ValueError("No measured approach tangent for the original stem")
        self.tangent = tangent/np.linalg.norm(tangent)
        return result

    def cartesian(self, start, target):
        from moveit_msgs.srv import GetStateValidity

        axis = self.axis
        if axis is None:
            return super().cartesian(start,target)
        try:
            return super().cartesian(start,target)
        except RuntimeError as error:
            if str(error)!="Both twist directions were refused by collision/FK checks":
                raise
        raw = dict(zip(start.joint_state.name,start.joint_state.position))
        initial = np.array([raw[n] for n in JOINTS+FINGERS])
        xyz,orientation = self.plant.pose(initial[:6])
        lateral = np.cross(axis,self.tangent)
        rates = joint_limits(self.arm.scenario.parent/"vehicle.urdf")[2][:6]

        def collision(q):
            req = GetStateValidity.Request(robot_state=self.arm.state([*q,*initial[-2:]]),group_name="arm")
            return self.arm.call("/check_state_validity",GetStateValidity,req,timeout=3.).valid

        offsets = [np.zeros(3), .0017*self.tangent, -.0017*self.tangent, .0017*lateral, -.0017*lateral]
        for shift in offsets:
            for angle in (stem.ANGLE_RAD,-stem.ANGLE_RAD):
                try:
                    states,positions,rotations,_ = loaded.continue_ik(self.plant,initial[:6],xyz,orientation,
                                                                     [(xyz+shift,1.)],angle*axis)
                    checked = loaded.checked_path(self.plant,states,positions,rotations,collision)
                    if max(float(np.linalg.norm(self.plant.pose(q)[0]-xyz)) for q in states)>stem.MAX_TIP_DRIFT_M:
                        raise RuntimeError("The continuous stem twist exceeds the original fixed-tip tolerance")
                except (ValueError,RuntimeError):
                    continue
                self.arm.event("continuous_grip_twist_checked", angle_rad=angle, tip_shift_m=shift.tolist(), **checked)
                return loaded.trajectory(states,positions,rotations,rates)
        raise RuntimeError("No continuous collision-checked twist stays inside the original contact envelope")


def prepare(source, root, count):
    protocol = source/"protocol.json"
    config = read(protocol)
    require_hashes(config["inputs"])
    cases = []
    for task in config["tasks"]:
        snapshot = source/"results"/f"{task['key']}.json"
        if snapshot.exists() and read(snapshot)["verified"]:
            continue
        cases.append(task)
    selected = cases[:count]
    if not selected:
        raise ValueError("No unresolved stationary captures remain for this continuation")
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",config | dict(inputs=config["inputs"]|fingerprints([protocol,Path(__file__),Path(loaded.__file__)]),
                          tasks=selected,scope="Independent stow-to-tray data; retries retain all prior records."))


def worker(root,key):
    first = orbit.carry

    def carry(*args):
        try:
            return first(*args)
        except RuntimeError as error:
            if str(error)!="No checked loaded trajectory around the shoulder reaches an inner tray slot":
                raise
        return loaded.carry(*args)

    with patch.object(orbit,"carry",carry),patch.object(stem,"TwistTraction",Twist):
        batch.worker(root,key)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","run","worker"))
    path = lambda s:Path(s).resolve()
    p.add_argument("--source",type=path)
    p.add_argument("--root",type=path,required=True)
    p.add_argument("--count",type=int,choices=range(1,49),default=28,metavar="1..48")
    p.add_argument("--key")
    args = p.parse_args()
    if args.command=="prepare":
        if args.source is None:
            p.error("--source is required")
        prepare(args.source,args.root,args.count)
    elif args.command=="worker":
        worker(args.root,args.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(args.root)
