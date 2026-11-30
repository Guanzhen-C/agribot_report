"""Run real simulated contact pairs while matching the measured robot pose."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import re

from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState
from linkattacher_msgs.srv import AttachLink, DetachLink
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
from std_srvs.srv import Empty

from agribot_hil_apple.harvest import Harvester, pose
from full_local import prepare, start_stack
from task_vla_rollout import WholePick, quaternion, xyz
from task_vla_wire import Action
from .approach_trial import snapshot
from .chain_sweep import PREGRASP_DISTANCE
from .contact_protocol import OPEN_M
from .contact_trial import ContactHarvester, add_validation_group, move, separate_probe_stem
from .joint_stations import read, save
from .stem_match_plan import BRANCH_MATCH_M, RESET_HEIGHT_M, SCHEMA, branch_point, comparable, pivot, pose_gap


class TreeFixture:
    def __init__(self, arm, model):
        if not re.fullmatch(r"harvest_apple_[1-9][0-9]*", model) or not arm.parking_engaged:
            raise ValueError("The measurement needs one registered simulated fruit and a locked vehicle")
        self.arm, self.model = arm, model
        self.args = dict(model1_name="orchard_geometry", link1_name="orchard_world_link",model2_name=model,link2_name="fruit")
        self.nominal = self.measure()

    def measure(self):
        result = self.arm.call("/gazebo/get_entity_state", GetEntityState,
                               GetEntityState.Request(name=self.model+"::fruit",reference_frame="world"), timeout=5.)
        if not result.success:
            raise RuntimeError("Gazebo could not measure the selected simulated fruit link")
        p = result.state.pose
        return [*map(float,xyz(p.position)),*map(float,quaternion(p.orientation))]

    def reseat(self, target, *, reset=False):
        shift = np.subtract(target[:3],self.nominal[:3])
        if not self.arm.parking_engaged or not np.isfinite(target).all() or (
                not reset and np.linalg.norm(shift) > .04 or reset and not np.allclose(shift,[0.,0.,RESET_HEIGHT_M])):
            raise RuntimeError("Refusing an unregistered or unparked simulated fruit position")
        call = self.arm.call
        call("/pause_physics",Empty,Empty.Request(),timeout=5.)
        detached = False
        try:
            left = call("/DETACHLINK",DetachLink,DetachLink.Request(**self.args),timeout=5.)
            if not left.success:
                raise RuntimeError("Cannot release the private tree joint for a reset: "+left.message)
            detached = True
            state = EntityState(name=self.model, reference_frame="world", pose=pose(target[:3],target[3:]))
            updated = call("/gazebo/set_entity_state",SetEntityState,SetEntityState.Request(state=state),timeout=5.)
            if not updated.success:
                raise RuntimeError("Gazebo rejected the private fixture pose intervention")
            attached = call("/ATTACHLINK",AttachLink,AttachLink.Request(**self.args),timeout=5.)
            if not attached.success:
                raise RuntimeError("Cannot re-anchor the moved fruit: "+attached.message)
            detached = False
        finally:
            # A failed reattachment terminates this isolated scene while paused.
            if not detached:
                call("/unpause_physics",Empty,Empty.Request(),timeout=5.)
        self.arm.settle(.20,self.arm.get_clock().now().nanoseconds)
        observed = self.measure()
        dx, dr = pose_gap(observed,target)
        if dx > .0007 or dr > .012:
            raise RuntimeError(f"Private fixture did not settle at the requested pose ({dx:.6f} m, {dr:.6f} rad)")
        return observed


def refreshed_scene(arm, pick):
    arm.environment(arm.wait_observation())
    body, _, _, _ = pick.paper_chain.read_target(pick.model)
    separate_probe_stem(arm,body)


def probe(arm, pick, fixture, request, output, terminal, next_stamp, reference, jaw, stem):
    output.mkdir()
    nominal = fixture.nominal
    intended = pivot(nominal,stem,jaw,request["angle_deg"])
    live = fixture.reseat(intended)
    row = dict(request,model=pick.model,fruit_after_reseat=live,intended_fruit=intended,
               branch_drift_m=float(math.dist(branch_point(live,stem),branch_point(nominal,stem))),
               observation=None)
    if row["branch_drift_m"] > BRANCH_MATCH_M:
        raise RuntimeError("A perturbed stem moved its original branch tip")
    try:
        refreshed_scene(arm,pick)
        move(arm,terminal,pick.q)
    except (RuntimeError, ValueError) as exc:
        row.update(label="planning_rejected",reason=str(exc))
    else:
        try:
            obs = snapshot(pick,output/"preclose.npz",terminal,next_stamp)
            row["observation"] = obs
            next_stamp = obs["matched_ns"]
            with np.load(obs["path"],allow_pickle=False) as data:
                pair = (data["tcp_in_base"].tolist(),data["base_in_world"].tolist())
            if reference is None:
                if request["angle_deg"] != 0 or obs["tcp_error_m"] > TCP_REFERENCE_M:
                    raise ValueError("No measured neutral terminal reference")
                reference = pair
            if not comparable(*pair,*reference):
                raise ValueError("The actual open-arm or base pose did not match the neutral pose")
            row.update(tcp=pair[0],base=pair[1],fruit_before_close=fixture.measure())
            if pose_gap(row["fruit_before_close"],live)[0] > .002:
                raise ValueError("The fruit moved during the open approach")
        except (TimeoutError, ValueError) as exc:
            row.update(label="unmatched_observation",reason=str(exc))
        else:
            try:
                row.update(arm.measure_closure(pick.model,output))
            except ValueError as exc:
                row.update(label="closure_rejected",reason=str(exc))
            row["fruit_after_probe"] = fixture.measure()
            row["socket_drift_m"], row["socket_drift_rad"] = pose_gap(row["fruit_before_close"],row["fruit_after_probe"])
    save(output/"outcome.json",row)
    # The only reset moves the fruit out of reach after recording. The real jaw
    # observations, grasp attempt and labels are never taken with this reset state.
    reset = [nominal[0],nominal[1],nominal[2]+RESET_HEIGHT_M,*nominal[3:]]
    fixture.reseat(reset,reset=True)
    refreshed_scene(arm,pick)
    move(arm,pick.target,pick.q)
    arm.fingers(OPEN_M)
    arm.event("stem_pivot_probe",angle_deg=request["angle_deg"],probe_index=request["index"],outcome=row["label"],
              branch_drift_m=row["branch_drift_m"],measured_tcp=row.get("tcp"),reset="out of arm reach, after evidence")
    return row,next_stamp,reference


TCP_REFERENCE_M = .004


def collect(arm, job, manifest, output):
    base = arm.wait_observation()["base_in_world"]
    roll,pitch,yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
    if (not np.isfinite(base).all() or math.dist(base[:2],job["park"][:2]) > .06 or
            abs(math.remainder(yaw-job["park"][2],math.tau)) > .10 or max(abs(roll),abs(pitch)) > .15 or
            abs(base[2]-manifest["spawn"][2]) > .25):
        raise RuntimeError("The research vehicle did not settle at the declared stop")
    possible = arm.candidates()
    if len(possible)!=1 or len(possible[0])!=1:
        raise RuntimeError("This intervention requires a single registered fruit")
    pick = WholePick(arm,possible[0],"left",output/"unused_task_dir")
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        fixture = TreeFixture(arm,pick.model)
        terminal = pick.target+PREGRASP_DISTANCE*pick.direction
        settled = arm.wait_observation()["base_in_world"]
        jaw = Rotation.from_quat(settled[3:]).apply(Rotation.from_quat(pick.q).apply([0.,1.,0.]))
        stem = manifest["fruit_socket_to_branch_m"][pick.model]
        anchor = snapshot(pick,output/"staging_open.npz",pick.target,(-1,-1))
        save(output/"setup.json",dict(model=pick.model,site=job["site"],job=job,nominal_fruit=fixture.nominal,
             branch_anchor=branch_point(fixture.nominal,stem).tolist(),stem_m=stem,jaw_world=jaw.tolist(),
             terminal_in_base=[*terminal.tolist(),*list(pick.q)],anchor=anchor,parked_base=settled,
             scope="Only a private native model moves between reset episodes; all measured closes keep the tree fixture attached."))
        reference, stamp, rows = None,anchor["matched_ns"],[]
        for request in job["probes"]:
            row,stamp,reference = probe(arm,pick,fixture,request,output/f"probe_{request['index']:02d}",
                                        terminal,stamp,reference,jaw,stem)
            rows.append(row)
        fixture.reseat(fixture.nominal)
        refreshed_scene(arm,pick)
        Harvester.stow(arm)
        arm.transit_hold(True)
        return dict(job=job,reference=reference,trials=rows,physical_can=False)
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--job",required=True)
    args = p.parse_args()
    data = read(args.plan)
    if (data["schema"]!=SCHEMA or os.environ.get("ROS_LOCALHOST_ONLY")!="1" or os.environ.get("ROS_DOMAIN_ID")!="96"):
        raise RuntimeError("Use the no-CAN loopback simulation launcher")
    job, = (j for j in data["jobs"] if j["id"]==args.job)
    catalog = read(Path(data["catalogue"]))
    root = args.output.resolve()
    root.mkdir(exist_ok=False,parents=True)
    scene = root/"scene"
    chain = dict(weights=data["chain"],order="learned",budget=14,ik_sec=.32,plan_sec=.75,overview_first=True,ik_priority=True)
    manifest = prepare(Path(catalog["source"]),scene,True,job["park"],True,wood_cache=Path(catalog["wood_cache"]),
                       paper_sites=[job["site"]],paper_chain=chain)
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,root,True)
            arm = ContactHarvester(scene/"rdk",root)
            try:
                save(root/"probe_summary.json", collect(arm,job,manifest,root))
            except Exception as exc:
                arm.event("stem_match_failure",error=str(exc))
                raise
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__=="__main__":
    main()
