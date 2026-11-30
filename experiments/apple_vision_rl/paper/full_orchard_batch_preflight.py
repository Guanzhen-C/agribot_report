"""Combine sealed original stops only after checking every new inter-stop leg."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import yaml

from . import full_orchard_departure_frontier as departure
from . import full_orchard_empty_tray_batch as batch
from .approach_capture import fingerprints, require_hashes
from .full_orchard_axial_capture import checked_depths
from .full_orchard_collect import UNLOAD_MODE, load_plan
from .full_orchard_teacher_hints import SCHEMA as HINTS
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid


def stops(frontiers, route, roster, drift, pins):
    selected = {}
    trees = {row["site"]: row["tree"] for row in roster["rows"]}
    for frontier in frontiers:
        signed = read(frontier)
        record, = signed["passes"]
        plan = Path(record["plan"])
        if record["inputs"] != fingerprints([plan]):
            raise ValueError("The admitted singleton plan has changed")
        spec, sites = load_plan(plan, allow_unloading=True)
        site, = sites
        park, = (leg["harvest"] for leg in spec["legs"] if leg["harvest"])
        hints_file = Path(spec["teacher_hints"])
        hints = read(hints_file)
        if (site in selected or site not in trees or record["sites"] != sites or spec["unload_mode"] != UNLOAD_MODE or
                spec["source"] != route["source"] or spec["full_map"] != route["map"] or
                spec["fixed_waypoints"] != route["waypoints"] or spec["start"] != route["pose"] or
                hints["schema"] != HINTS or hints["bias"] != drift["bias"]):
            raise ValueError("All parks must be distinct sealed stops on the same original route")
        book = Path(hints["book"])
        depths = checked_depths(spec, read(book), drift["bias"]["perturbation"])
        hint = hints["hints"][site]
        if hint["request"] != park["pose"] or hints["depths"] != depths or len(park["models"]) < 3:
            raise ValueError("The parking pose or its stem-depth witness was changed")
        lead = math.dist(park["pose"][:2], park["lead_in"][:2])
        nominal = {k: v for k, v in park.items() if k not in ("lead_in", "rejoin", "sites")}
        selected[site] = dict(site=site, tree=trees[site], park=nominal, lead_m=lead, guide=park.get("rejoin"),
                              starts=departure.departure_starts(park, park["models"][:3], drift["drift_samples"]),
                              hints=hint["options"], depth=depths.get(site), source_record=record)
        pins.update(signed["inputs"] | spec["inputs"] | hints["inputs"] | fingerprints([frontier, plan, hints_file, book]))
    return sorted(selected.values(), key=lambda option: option["park"]["arc_m"])


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (departure.DOMAIN, "1"):
        raise RuntimeError("Only the isolated local Smac planner may screen the combined harvest route")
    fixed, stock, config = (a.campaign / name for name in
                            ("fixed_route.json", "route_fruit_inventory.json", "nav2_planning.yaml"))
    route, roster, drift = map(read, (fixed, stock, a.drift))
    if (len(a.frontier) < 2 or len(roster["rows"]) != 1016 or len(route["waypoints"]) != 23 or
            [anchor["pose"] for anchor in roster["anchors"]] != route["waypoints"] or not drift["drift_samples"]):
        raise ValueError("Need the original orchard, original waypoints and recorded departure perturbations")
    nav = Path(route["source"]) / "rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    grid = Grid.read(Path(route["map"]))
    wood = read(a.wood)
    projected, *_ = grid.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)
    fields = grid, replace(grid, pixels=projected)
    pins = (route["inputs"] | roster["inputs"] | drift["inputs"] |
            fingerprints([Path(__file__), Path(batch.__file__), Path(departure.__file__), fixed, stock, config,
                          a.drift, a.wood, grid.path, grid.image_path, nav]))
    ordered = stops(a.frontier, route, roster, drift, pins)
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    checked_groups, trials, cache = {}, [], {}
    with contextmanager(departure.planner)(grid, config, route["pose"], a.output) as query:
        def check(group):
            legs, selected = departure.materialize(roster["anchors"], group, grid, footprint)
            names = tuple(p["site"] for p in selected)
            starts, prior = [route["pose"]], None
            report = dict(sites=names, accepted=False, legs=[])
            for i, leg in enumerate(legs):
                park = leg["harvest"]
                guide = prior["guide"] if prior else None
                key = tuple(map(tuple, starts)), tuple(map(tuple, leg["goals"])), guide is not None, park is not None
                if key not in cache:
                    cache[key] = departure.native_leg(query, starts, leg["goals"], fields, footprint,
                                                      parking=park["pose"] if park else None, guide=guide,
                                                      departure=prior is not None)
                passed, checks = cache[key]
                report["legs"].append(dict(index=i+1, required=leg["passes"], goals=leg["goals"],
                                          starts_expected=len(starts), accepted=passed, checks=checks))
                print(json.dumps(dict(sites=names, leg=i+1, passed=passed, starts=len(checks))), flush=True)
                if not passed:
                    break
                if park:
                    prior = selected[i]
                    starts = prior["starts"]
            else:
                report["accepted"] = True
                checked_groups[names] = legs
            trials.append(report)
            return report["accepted"]

        # Every singleton already has a native and a signed live-capture plan.
        # Keep those exact plans if the multi-stop arrangement cannot be joined.
        groups, _ = departure.pack(ordered, len(ordered), lambda options: len(options) == 1 or check(options))
    review = a.output / "checked_interstop_legs.json"
    save(review, dict(inputs=pins, proposed_sites=[p["site"] for p in ordered], trials=trials,
                      scope="Native planning only; no parking, harvest or trajectory completed in this step."))
    bound = pins | fingerprints([review])
    output = []
    for i, group in enumerate(groups, 1):
        if len(group) == 1:
            output.append(group[0]["source_record"])
            continue
        names = tuple(p["site"] for p in group)
        draft = departure.finish_plan(a.output / f"pass_{i:03d}", checked_groups[names], group, route, drift["bias"], bound)
        plan = draft.with_name("certified_empty_tray_capture_pass.json")
        save(plan, read(draft) | dict(empty_tray_policy=batch.POLICY))
        spec, sites = load_plan(plan, allow_unloading=True)
        if sites != list(names) or batch.batch_sites(spec) != sites:
            raise ValueError("Empty-tray batch no longer matches the preflight ordering")
        output.append(dict(sites=sites, plan=str(plan), inputs=fingerprints([plan])))
    require_hashes(bound)
    save(a.output / "frontier.json", dict(inputs=bound, passes=output, sites_screened=len(ordered),
                                        parks_screened=len(ordered), scope="Preflight only; not training evidence."))
    print(json.dumps(dict(groups=[p["sites"] for p in output])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "drift", "wood", "output", "frontier"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True,
                            **({"action": "append"} if name == "frontier" else {}))
    run(parser.parse_args())
