"""Run the wrist-conditioned VLA without replacing any mover or safety check."""

import argparse
from pathlib import Path
from unittest.mock import patch

from .. import grounded_native_joint_wire as stock,wrist_conditioned_native_wire as wrist
from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_orchard_live as steady,full_orchard_native_vla as mobile
from . import limit_guarded_native_vla as live
from .approach_capture import fingerprints
from .joint_stations import read


def run(a):
    fitted=read(a.fit)["results"][TCP_AND_JOINTS]
    if fitted.get("wrist_readiness_context")!=wrist.CONTEXT_SCHEMA:
        raise ValueError("A measured wrist-context checkpoint is required")
    original,route=steady.save,mobile.route.save

    def registered(sink):
        def emit(path,doc):
            if path.name in ("protocol.json","capture_protocol.json"):
                wire=Path(wrist.__file__)
                files=[Path(__file__),wire,wire.with_name("wrist_conditioned_native_actor.py")]
                doc |= dict(wrist_readiness_context=wrist.CONTEXT_SCHEMA,inputs=doc["inputs"]|fingerprints(files))
            return sink(path,doc)
        return emit

    with (patch.object(stock,"connect",wrist.connect),patch.object(steady,"save",registered(original)),
          patch.object(mobile.route,"save",registered(route))):
        live.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="use",required=True)
    for form,extra in (("park",("reference",)),("route",("plan","wood"))):
        sub=modes.add_parser(form)
        for key in ("bench","fit","fixed-plugin","output",*extra):
            sub.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
        sub.add_argument("--chunks",type=int,choices=range(1,129),default=128,metavar="1..128")
    run(p.parse_args())
