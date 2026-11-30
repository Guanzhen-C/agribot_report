"""Keep VLA commands unchanged while sampling the simulated arm trajectory at its intended cadence."""

import argparse
from pathlib import Path
import os
from unittest.mock import patch

from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_adapted_wide_live as wide
from . import continuous_orchard_live as live
from . import orchard_arm_clock_replay as timing
from .approach_capture import fingerprints
from .joint_stations import save


def check_scope():
    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("97","1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Precise arm timing is limited to the dedicated local Gazebo test")


def run(args):
    import full_local as engine

    check_scope()
    plugin = timing.clock_plugin()
    prepare, original_save = engine.prepare, live.save
    wait = engine.VisualHarvester.wait_joint_goal

    def generated(*positional,**keywords):
        scene = positional[1] if len(positional)>1 else keywords["scene"]
        world = prepare(*positional,**keywords)
        timing.insert_clock(scene,plugin)
        return world

    def measured(self,target,sim_duration):
        try:
            return wait(self,target,sim_duration)
        except (RuntimeError,TimeoutError):
            path = args.output/"terminal_joint_tracking.json"
            readings = {name:float(self.joints[name]) for name in target if name in self.joints}
            save(path,dict(target_radians={k:float(v) for k,v in target.items()},actual_radians=readings,
                errors_rad={k:readings[k]-float(v) for k,v in target.items() if k in readings},
                sim_stamp_ns=self.get_clock().now().nanoseconds,
                scope="Terminal real simulator feedback; no more model commands were issued."))
            raise

    def protocol(path,payload):
        if path.name=="protocol.json":
            payload |= dict(experimental_arm_servo_clock=timing.ARM_TOPIC,navigation_clock=timing.NATIVE,
                inputs=payload["inputs"]|fingerprints([plugin,Path(__file__),Path(timing.__file__)]))
        return original_save(path,payload)

    with (patch.object(engine,"prepare",generated),patch.object(engine.VisualHarvester,"wait_joint_goal",measured),
          patch.object(live,"save",protocol),patch.object(timing,"check_scope",check_scope),
          timing.patched_arm_clock(engine)):
        wide.run(args)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("reference","bench","fixed-plugin","output","fit"):
        p.add_argument("--"+f,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
