"""Validate only a wide-adapted VLA in the original orchard physical plant."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from ..continuous_joint_observation import TCP_AND_JOINTS
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save as write

WIDE_FOV = math.radians(104.)


def qualified(entry):
    return (entry.get("wide_action_updates",0)>=1 and
            math.isclose(entry.get("trained_wide_hfov_rad",0.),WIDE_FOV,rel_tol=0.,abs_tol=1.e-8))


def run(args):
    import full_local as engine
    from . import continuous_orchard_live as live
    from . import continuous_retimed_live as retimed
    from . import continuous_sim_collision_probe as collision
    from .observe_wider_overview import WIDE_FOV as measured_lens

    if not math.isclose(measured_lens,WIDE_FOV,rel_tol=0.,abs_tol=1.e-8):
        raise ValueError("Live optics and training registration no longer agree")

    entry = read(args.fit)["results"][TCP_AND_JOINTS]
    if not qualified(entry):
        raise ValueError("The old checkpoint cannot run on the new focal geometry")
    require_hashes({entry["weights"]:entry["weights_sha256"]})
    prepare,save,wait = engine.prepare,live.save,retimed.wait_for_still

    def adapted(*positional,**keywords):
        built = prepare(*positional,**keywords)
        scene = positional[1] if len(positional)>1 else keywords["scene"]
        file = scene/"world.sdf"
        world = ET.parse(file)
        camera = world.find(".//link[@name='base_link']/sensor[@name='apple_task_overview']/camera/horizontal_fov")
        if camera is None or math.isclose(float(camera.text),WIDE_FOV):
            raise ValueError("Require unchanged original camera mount before applying the calibrated lens")
        camera.text = str(WIDE_FOV)
        world.write(file,encoding="utf-8")
        built.update(research_overview_hfov_rad=WIDE_FOV)
        (scene/"rdk/mission.json").write_text(json.dumps(built)+"\n")
        return built

    def signed(path,document):
        if path.name=="protocol.json":
            document |= dict(inputs=document["inputs"]|fingerprints([Path(__file__)]),
                trained_overview_horizontal_degrees=math.degrees(WIDE_FOV))
        return save(path,document)

    def measured_stop(arm):
        try:
            return wait(arm)
        except TimeoutError:
            now = arm.get_clock().now().nanoseconds
            samples = [(int(t),np.asarray(q,dtype=float)) for t,q in arm.measured]
            recent = [(t,q) for t,q in samples if 0 <= now-t <= 190_000_000]
            write(args.output/"terminal_stillness_feedback.json",
                dict(sim_now_ns=int(now),received=[[t,q.tolist()] for t,q in samples],
                     last_190ms_peak_to_peak=np.ptp([q for _,q in recent],axis=0).tolist() if recent else [],
                     scope="The original stillness guard rejected these feedback packets; no further command was issued."))
            raise

    args.collision_mode = collision.ENFORCE
    with (patch.object(engine,"prepare",adapted),patch.object(live,"save",signed),
          patch.object(retimed,"wait_for_still",measured_stop)):
        collision.run(args)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
