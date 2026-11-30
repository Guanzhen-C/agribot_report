"""Restage verified model-visited poses and record original panorama correction demonstrations."""

import argparse
from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

from .. import orchard_overview_panorama as optics
from . import continuous_orchard_live as live, orchard_vla_recovery_capture as recovery
from . import orchard_physical_pick as physical
from .approach_capture import fingerprints,require_hashes
from .collect_side_overview_demonstrations import SideRecorder
from .joint_stations import read,save
from .orchard_wide_recovery_capture import checked_packets
from .route_vla_stop import snapshot
from .stationary_orchard_multiview import YAW,side_views


def run(a):
    import full_local as engine
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("The teacher is only available on the private Gazebo loopback domain")
    prepare, observed, recorder_context = engine.prepare,live.observed_arm,physical.observe_dense
    recorder = None

    def panoramas(*args,**kwargs):
        model = prepare(*args,**kwargs)
        scene = args[1] if len(args)>1 else kwargs["scene"]
        optics.require_mount(model["task_overview_pose"])
        optics.require_mount(side_views(scene))
        sdf = scene/"world.sdf"
        tree = ET.parse(sdf)
        base = tree.find(".//model[@name='hil_ackermann']/link[@name='base_link']")
        base.remove(base.find("sensor[@name='apple_task_overview_wide']"))
        base.find("sensor[@name='apple_task_overview']/camera/horizontal_fov").text = str(optics.WIDE_FOV)
        tree.write(sdf,encoding="utf-8")
        model.update(research_overview_hfov_rad=optics.WIDE_FOV,research_overview_yaw_offsets_rad=YAW)
        (scene/"rdk/mission.json").write_text(json.dumps(model)+"\n")
        return model

    @contextmanager
    def camera_context(output):
        nonlocal recorder
        with recorder_context(output) as active:
            recorder = active
            yield active

    def measured_arm(impl):
        class TeacherArm(observed(impl)):
            def __init__(self,*args):
                super().__init__(*args)
                self.sides = {k:deque(maxlen=24) for k in ("left","right")}
                for key,queue in self.sides.items():
                    self.create_subscription(Image,f"/apple_rl/overview_{key}/image_raw",
                        lambda msg,q=queue:q.append((live.stamp_ns(msg),msg)),qos_profile_sensor_data)

            def transit_hold(self,enabled):
                folder = recorder.active if recorder is not None else None
                super().transit_hold(enabled)
                if not enabled or folder is None:
                    return
                receipt = folder/"recording.json"
                deadline = time.monotonic()+4.
                while time.monotonic()<deadline:
                    if recorder.stream is None and recorder.hold is True and receipt.is_file():
                        if read(receipt)["terminal_hold_observed"] is True:
                            return
                    time.sleep(.025)
                raise TimeoutError("Recovery did not record the genuine terminal hold")
        return TeacherArm

    def nominate(_,spec):
        rows,pins = checked_packets(a.source,spec,a.manifest)
        return rows,pins|fingerprints([Path(__file__),Path(SideRecorder.__module__.replace(".","/")+".py")])

    with (patch.object(engine,"prepare",panoramas),patch.object(physical,"Recorder",SideRecorder),
          patch.object(physical,"observe_dense",camera_context),patch.object(live,"observed_arm",measured_arm),
          patch.object(live,"synchronized",lambda arm,plant,minimum:snapshot(arm,plant,minimum,a.output)),
          patch.object(recovery,"packets",nominate)):
        recovery.run(a.reference,a.bench,a.fixed_plugin,a.source,a.source,a.output)
    proof = a.output/"recorded_recoveries.json"
    report = read(proof)
    cases = [r for r in report["cases"] if r["status"]=="captured"]
    if not cases:
        raise RuntimeError("None of the physically visited model states could be corrected")
    side_tapes = [a.output/"continuous"/r["episode"]/"side_lenses.jsonl" for r in cases]
    pins = report["inputs"]|fingerprints([proof,*side_tapes,Path(__file__)])
    require_hashes(pins)
    save(a.output/"verified_four_lens_recovery.json",dict(source=str(a.source),cases=cases,inputs=pins,
         scope="Actual training-only teacher correction to pre-grasp from a visited model posture. No grasp or autonomy is claimed."))
    print(json.dumps(dict(captures=len(cases),windows=sum(r["windows"] for r in cases))),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","reference","manifest","bench","fixed-plugin","output"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    run(parser.parse_args())
