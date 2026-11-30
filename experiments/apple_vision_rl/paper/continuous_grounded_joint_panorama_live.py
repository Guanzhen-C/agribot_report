"""Keep native action certification and geometry checks for the visual adapter trial."""

import argparse
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from .. import grounded_native_joint_wire
from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_native_joint_panorama_live as joint, continuous_orchard_live as live
from .approach_capture import fingerprints
from .joint_stations import read, save as receipt


CONTEXT = "lite6-native-panorama-grounded-state-token-v1"


def run(a):
    import full_local as engine

    if read(a.fit)["results"][TCP_AND_JOINTS].get("image_only_context")!=CONTEXT:
        raise ValueError("Refuse to run a checkpoint not fitted with the camera adapter")
    save,prepare,observe = live.save,engine.prepare,live.observed_arm
    plugin = a.observer_plugin
    if plugin.name!="libapple_research_gripper_observer.so" or not plugin.is_file():
        raise ValueError("The isolated Gazebo experiment requires the registered read-only physics observer")

    def with_contact_recorder(*args,**kwargs):
        cfg = prepare(*args,**kwargs)
        scene = args[1] if len(args)>1 else kwargs["scene"]
        world = scene/"world.sdf"
        doc = ET.parse(world)
        element = ET.SubElement(doc.find("world"),"plugin",name="apple_research_gripper_observer",filename=str(plugin))
        ET.SubElement(element,"trace").text = str(a.output/"native_gripper_contact.jsonl")
        doc.write(world,encoding="utf-8")
        return cfg

    def base_state(eng):
        class ObservedBase(observe(eng)):
            def parking_fixture(self,engage):
                super().parking_fixture(engage)
                if engage:
                    spec = self.observation
                    receipt(a.output/"audit_actual_base_pose.json",dict(base_in_world=spec["base_in_world"],
                        stage="after original physical parking constraint",sim_ns=self.get_clock().now().nanoseconds,
                        scope="Retrospective evidence, never actor input."))
        return ObservedBase

    def explained(path,value):
        if path.name=="protocol.json":
            value |= dict(image_context=CONTEXT,inputs=value["inputs"]|
                          fingerprints([Path(__file__),Path(grounded_native_joint_wire.__file__),plugin]))
        return save(path,value)

    with (patch.object(joint.native,"connect",grounded_native_joint_wire.connect),
          patch.object(live,"save",explained),patch.object(engine,"prepare",with_contact_recorder),
          patch.object(live,"observed_arm",base_state)):
        joint.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    p.add_argument("--observer-plugin",type=Path,default=Path(__file__).resolve().parents[3]/
                   ".local/apple_vision_rl/build/gripper_observer_449/libapple_research_gripper_observer.so")
    run(p.parse_args())
