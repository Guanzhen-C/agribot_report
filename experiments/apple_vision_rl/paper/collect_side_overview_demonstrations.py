"""Record synchronized side RGB alongside original mechanically witnessed demonstrations."""

import argparse
from collections import deque
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from ..capture_continuous_chunk import MAX_CMD_AGE_NS, MAX_JOINT_AGE_NS, PERIOD_NS, save_rgb
from ..continuous_chunk import MAX_CAMERA_AGE_NS, MAX_STEREO_SKEW_NS, causal_sample
from . import orchard_physical_pick as physical
from . import orchard_rehearsed_loaded_batch as teacher, orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stationary_orchard_multiview import WIDE_FOV, YAW, side_views


def register(a):
    roster = read(a.survey/"protocol.json")["cases"]
    splits = {}
    for r in read(a.manifest)["rows"]:
        splits.setdefault(r["tree"],set()).add(r["split"])
    plans, base = [],None
    pins = fingerprints([a.survey/"protocol.json",a.manifest,a.fixed_plugin,Path(__file__)])
    for row in roster:
        evidence = a.optical/row["site"]/"vision.json"
        if not evidence.is_file() or splits.get(row["tree"])!={"train"} or row["split"]!="train":
            continue
        observation = read(evidence)
        views = observation["directions"]
        if views["wide"]["status"]=="supported" or not any(views[k]["status"]=="supported" for k in ("left","right")):
            continue
        if observation["tree"]!=row["tree"] or observation["site"]!=row["site"]:
            raise ValueError("Side-camera RGB and source orchard tree have different identities")
        proof = Path(row["proof"])
        source = proof.parents[2]/"protocol.json"
        config = read(source)
        case, = (t for t in config["tasks"] if t["key"]==proof.parent.name)
        if (config["schema"]!=batch.SCHEMA or case["reference"]!=row["reference"] or
                case["site"]!=row["site"] or not np.allclose(case["park"],row["park"],rtol=0.,atol=1.e-6)):
            raise ValueError("Do not change the prior physically witnessed orchard stop")
        if base is None:
            base = config
        if any(config[k]!=base[k] for k in ("schema","source","bench")):
            raise ValueError("Require the same simulator plant in this multiview demonstration cohort")
        require_hashes(observation["inputs"]|read(proof)["signed"])
        pins |= config["inputs"]|fingerprints([evidence,proof,source])
        plans.append(case)
    if len({c["tree"] for c in plans})<3:
        raise ValueError("Need at least three original training trees with a measured side-view gain")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",base|dict(inputs=pins,tasks=plans,fixture=str(a.fixed_plugin),
        scope="Three real overview directions plus wrist. Teachers offline only; no fruit poses enter the exported observations."))
    print(json.dumps(dict(sites=[c["site"] for c in plans])),flush=True)


class SideRecorder(physical.Recorder):
    def __init__(self,*args):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        self.sides = {k:deque(maxlen=24) for k in ("left","right")}
        self.side_stream = None
        super().__init__(*args)
        for k,q in self.sides.items():
            self.create_subscription(Image,f"/apple_rl/overview_{k}/image_raw",
                lambda m,cache=q:self.save_stamped(cache,m,m),qos_profile_sensor_data)

    def open_episode(self,episode,stop_tick):
        super().open_episode(episode,stop_tick)
        self.side_stream = (self.active/"side_lenses.jsonl").open("x",buffering=1)
        self.last_side_tick = self.last_tick

    def finish(self,observed_hold):
        if self.side_stream is not None:
            self.side_stream.close()
            self.side_stream = None
        super().finish(observed_hold)

    def tick(self):
        super().tick()
        if self.side_stream is None:
            return
        for t in range(self.last_side_tick+PERIOD_NS,self.last_tick+1,PERIOD_NS):
            self.last_side_tick = t
            if (causal_sample(self.joints,t,MAX_JOINT_AGE_NS) is None
                    or causal_sample(self.commands,t,MAX_CMD_AGE_NS) is None):
                continue
            eyes = {"wrist":self.wrist,"wide":self.overview}|self.sides
            matched = {k:causal_sample(q,t,MAX_CAMERA_AGE_NS) for k,q in eyes.items()}
            if any(m is None for m in matched.values()):
                continue
            ns = {k:m[0] for k,m in matched.items()}
            if max(ns.values())-min(ns.values())>MAX_STEREO_SKEW_NS:
                continue
            names = {k:f"{t}_{k}.jpg" for k in self.sides}
            for k,path in names.items():
                save_rgb(matched[k][1],self.active/path)
            self.side_stream.write(json.dumps(dict(t_ns=t,frames=names,stamps_ns=ns))+"\n")


def worker(root,key):
    import full_local as engine

    prepare = engine.prepare
    def camera(*args,**kwargs):
        result = prepare(*args,**kwargs)
        scene = args[1] if len(args)>1 else kwargs["scene"]
        side_views(scene)
        path = scene/"world.sdf"
        doc = ET.parse(path)
        link = doc.find(".//model[@name='hil_ackermann']/link[@name='base_link']")
        link.remove(link.find("sensor[@name='apple_task_overview_wide']"))
        link.find("sensor[@name='apple_task_overview']/camera/horizontal_fov").text = str(WIDE_FOV)
        doc.write(path,encoding="utf-8")
        result.update(research_overview_hfov_rad=WIDE_FOV,research_overview_yaw_offsets_rad=YAW)
        (scene/"rdk/mission.json").write_text(json.dumps(result)+"\n")
        return result

    with (patch.object(engine,"prepare",camera),patch.object(physical,"Recorder",SideRecorder)):
        teacher.worker(root,key)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("register","run","worker"))
    for k in ("root","survey","optical","manifest","fixed-plugin"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--key")
    a = p.parse_args()
    if a.command=="register":
        register(a)
    elif a.command=="worker":
        worker(a.root,a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
