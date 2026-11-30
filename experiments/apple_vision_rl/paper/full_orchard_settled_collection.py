"""Apply measured parking stabilization to new continuous orchard collections."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import full_orchard_dense_frontier as dense, full_orchard_guarded_frontier as campaign
from .approach_capture import fingerprints
from .full_orchard_settled_replay import guarded_capture


def capture(a):
    write = dense.collect.save

    def signed(path, data):
        if path == a.output/"capture_protocol.json":
            data = data | dict(inputs=data["inputs"] | fingerprints([Path(__file__)]))
        return write(path,data)

    def observe(plan, wood, output, fixed_plugin, brake_plugin):
        dense.capture(argparse.Namespace(plan=plan,wood=wood,output=output,
                                        fixed_plugin=fixed_plugin,brake_plugin=brake_plugin))

    with patch.object(dense.collect,"save",signed):
        guarded_capture(observe,a.plan,a.wood,a.output,a.fixed_plugin,a.brake_plugin)


def run(a):
    original = campaign.isolated_command

    def launch(module,domain,options):
        if module != "full_orchard_dense_frontier" or domain != 94:
            raise ValueError("Only the original private continuous capture can be launched")
        return original("full_orchard_settled_collection",domain,options)

    with patch.object(campaign,"isolated_command",launch):
        dense.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    path = lambda s:Path(s).resolve()
    for arg in ("plan","frontier"):
        mode.add_argument("--"+arg,type=path)
    for arg in ("wood","output","fixed-plugin","brake-plugin"):
        p.add_argument("--"+arg,type=path,required=True)
    for arg in ("snapshot","campaign","coverage"):
        p.add_argument("--"+arg,type=path)
    a = p.parse_args()
    if a.frontier:
        if not (a.snapshot and a.campaign and a.coverage):
            p.error("A frontier requires --snapshot, --campaign and --coverage")
        run(a)
    else:
        capture(a)
