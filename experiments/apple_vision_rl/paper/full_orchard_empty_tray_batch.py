"""Reuse witnessed unloading to keep each original-site demonstration empty-tray."""

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
from unittest.mock import patch

from . import full_orchard_collect as collect
from . import full_orchard_witnessed_unload as witnessed
from .approach_capture import fingerprints


POLICY = "one-item-until-witnessed-unload-v1"


def batch_sites(spec):
    stops = [leg["harvest"]["sites"] for leg in spec["legs"] if leg["harvest"]]
    if (spec.get("empty_tray_policy") != POLICY or spec.get("unload_mode") != collect.UNLOAD_MODE or
            len(stops) < 2 or any(len(sites) != 1 for sites in stops)):
        raise ValueError("Require a certified batch with one original fruit per stopped fixture")
    order = [stop[0] for stop in stops]
    if len(set(order)) != len(order):
        raise ValueError("An empty-tray batch cannot repeat a fruit")
    return order


@contextmanager
def single_item_limit(mission, allow_unloading):
    stock = mission.manifest
    if (mission.report["physical_can"] is not False or not allow_unloading or
            stock["maximum_harvest_count"] != 3):
        raise RuntimeError("The lower carry limit only applies to the stock private simulator tray")
    mission.report["empty_tray_policy"] = POLICY
    # The simulated tray remains unchanged. The collector invokes its existing
    # witnessed unloading operation before allowing a second item in custody.
    mission.manifest = stock | {"maximum_harvest_count": 1}
    try:
        yield
    finally:
        mission.manifest = stock


def verify_empty_tray(mission, site, observation):
    arm = mission.harvester
    earlier = {row["model"]: row["site"] for row in mission.report["captures"]}
    cargo = mission.report.get("unloads", [])
    released = {r["model"]: r["site"] for r in cargo if r["inside_tray"] and r["mode"] == collect.UNLOAD_MODE}
    if (mission.report["physical_can"] is not False or mission.manifest["maximum_harvest_count"] != 1 or
            mission.report.get("empty_tray_policy") != POLICY or not arm.parking_engaged or
            arm.report.get("harvested") or arm.report.get("held_fruit") or len(released) != len(cargo) or
            earlier != released):
        raise RuntimeError("Earlier verified deposits must be removed before the next empty-tray attempt")
    observed = observation
    if earlier:
        # The unload wrapper carries the pre-delete odometry witness to save_pick.
        observed = arm.wait_observation()
        shift, yaw = witnessed.difference(witnessed.planar(observation["base_in_world"]),
                                          witnessed.planar(observed["base_in_world"]))
        elapsed = observed["stamp"] - observation["stamp"]
        if (not math.isfinite(elapsed) or not 0. < elapsed <= witnessed.MAX_WITNESS_AGE_SEC or
                shift > witnessed.MAX_STILL_SHIFT_M or yaw > witnessed.MAX_STILL_YAW_RAD):
            raise RuntimeError("After unloading, require a fresh empty observation at the same braked pose")
    if set(earlier) & {r["model"] for r in observed["fruits"]}:
        raise RuntimeError("Earlier verified deposits must be removed before the next empty-tray attempt")
    mission.event("collection_empty_tray_verified", site=site, unloads=sorted(released),
                  drive_stamp_sec=observation["drive_stamp_sec"], observation_sim_sec=observed["stamp"])


def run(plan, wood, output, fixed_plugin, brake_plugin):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("This experimental carry limit must never leave the private simulator")
    spec, sites = collect.load_plan(plan, allow_unloading=True)
    if batch_sites(spec) != sites:
        raise ValueError("The order of the signed empty-tray targets changed")
    route, pick, save = collect.collect_route, collect.save_pick, collect.save
    pins = fingerprints([Path(__file__), plan])

    def route_with_limit(engine, mission, live_spec, scene, out, models, mesh, chains,
                         allow_unloading=False, review=None, can_leave=None):
        if live_spec != spec or out != output:
            raise RuntimeError("The current collector is not using the certified empty-tray route")
        with single_item_limit(mission, allow_unloading):
            return route(engine, mission, live_spec, scene, out, models, mesh, chains, allow_unloading,
                         review, can_leave)

    def empty_pick(engine, mission, out, scene, site, model, park, observation, mesh, chain, ingress):
        verify_empty_tray(mission, site, observation)
        return pick(engine, mission, out, scene, site, model, park, observation, mesh, chain, ingress)

    def signed_save(path, value):
        if path == output / "capture_protocol.json":
            value = value | dict(empty_tray_policy=POLICY, effective_carry_limit=1, inputs=value["inputs"] | pins)
        return save(path, value)

    with (patch.object(collect, "collect_route", route_with_limit),
          patch.object(collect, "save_pick", empty_pick),
          patch.object(collect, "save", signed_save)):
        witnessed.run(plan, wood, output, fixed_plugin, brake_plugin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "wood", "output", "fixed-plugin", "brake-plugin"):
        parser.add_argument("--" + arg, type=lambda s: Path(s).resolve(), required=True)
    ns = parser.parse_args()
    run(ns.plan, ns.wood, ns.output, ns.fixed_plugin, ns.brake_plugin)
