"""Repeat the fixed-pose acquisition with a research-only full retraction reset."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path

import rclpy

from agribot_hil_apple.harvest import FINGERS, JOINTS, Harvester
from full_local import prepare, start_stack
from .contact_protocol import OPEN_M
from .contact_trial import ContactHarvester, add_validation_group
from .joint_stations import read, save
from .stem_match_plan import RESET_HEIGHT_M, SCHEMA
from .stem_match_trial import collect


class RetractingHarvester(ContactHarvester):
    def measure_closure(self, model, directory):
        try:
            return super().measure_closure(model,directory)
        except RuntimeError as exc:
            if str(exc)!="The measured jaws did not reset to the common open position":
                raise
            raise ValueError("The open state did not persist at the close-command timestamp") from exc

    def fingers(self, opening):
        try:
            return super().fingers(opening)
        except TimeoutError:
            if opening!=OPEN_M or not self.parking_engaged:
                raise
            stop, = self.task_manifest["pickup_stops"]
            target, = stop["target_models"]
            i = int(target.rsplit("_",1)[-1])-1
            reset_z = self.task_manifest["apples"][i][2]+RESET_HEIGHT_M
            observed = next(f for f in self.wait_observation()["fruits"] if f["model"]==target)
            if abs(observed["socket_in_world"][2]-reset_z)>.025:
                raise
        staging = [self.joints[name] for name in JOINTS]
        self.event("stem_reset_moving_to_stow",reason="Jaw did not reopen at the staging pose",target=target)
        Harvester.stow(self)
        super().fingers(opening)
        goal = self.state([*staging,*[opening for _ in FINGERS]])
        self.execute(self.plan(self.state(),goal))
        self.event("stem_reset_reopened_at_stow",jaws=[self.joints[n] for n in FINGERS],ready=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--job",required=True)
    args = p.parse_args()
    data = read(args.plan)
    if (data["schema"]!=SCHEMA or data["reset"]!="stow_on_failed_reopen" or
            os.environ.get("ROS_LOCALHOST_ONLY")!="1" or os.environ.get("ROS_DOMAIN_ID")!="96"):
        raise RuntimeError("Use the isolated registered no-CAN simulator")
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
            arm = RetractingHarvester(scene/"rdk",root)
            try:
                save(root/"probe_summary.json",collect(arm,job,manifest,root))
            except Exception as exc:
                arm.event("stem_match_failure",error=str(exc))
                raise
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__=="__main__":
    main()
