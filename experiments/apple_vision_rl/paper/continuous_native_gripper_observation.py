"""Replay signed VLA execution with a private read-only Gazebo gripper observer."""

import argparse
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_orchard_live as live
from . import continuous_wide_precise_servo as precise
from .approach_capture import fingerprints


def run(args):
    import full_local as engine

    precise.check_scope()
    prepare, save = engine.prepare, live.save
    plugin = args.observer_plugin
    source = Path(__file__).with_name("sim_gripper_observer")/"gripper_observer.cpp"
    observer_pins = fingerprints([Path(__file__),plugin,source])

    def observe(*positional, **keywords):
        folder = positional[1] if len(positional)>1 else keywords["scene"]
        result = prepare(*positional, **keywords)
        world = folder/"world.sdf"
        doc = ET.parse(world)
        logger = ET.SubElement(doc.find("world"),"plugin",
                               name="apple_research_gripper_observer",filename=str(plugin))
        ET.SubElement(logger,"trace").text = str(args.output/"native_gripper_contact.jsonl")
        doc.write(world,encoding="utf-8")
        return result

    def sign(path, document):
        if path.name=="protocol.json":
            document |= dict(native_gripper_observer="read-only physics contacts and finger positions",
                             inputs=document["inputs"]|observer_pins)
        return save(path,document)

    with patch.object(engine,"prepare",observe), patch.object(live,"save",sign):
        precise.run(args)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("reference","bench","fixed-plugin","output","fit","observer-plugin"):
        p.add_argument("--"+f,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
