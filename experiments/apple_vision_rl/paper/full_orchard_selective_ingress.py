"""Qualify fixed orchard stops without discarding unrelated feasible stations."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_aligned_plan import add_lead_in, terminal_alignment
from .full_orchard_collect import UNLOAD_MODE, load_plan
from .full_orchard_pass_queue import path_check
from .joint_stations import save
from .mobile_map import Grid
from .orchard_smac_preflight import DOMAIN, planner


LENGTHS_M = (1.6, 1.28, 1.42, 1.78, 1.95, 2.12)


def qualify_legs(spec, check_stop, check_finish):
    fixed = spec["fixed_waypoints"]
    start = spec["start"]
    pending, admitted, choices = [], [], []
    for row in spec["legs"]:
        pending.extend(row["passes"])
        park = row["harvest"]
        if not park:
            continue
        if "lead_in" in park or "rejoin" in park:
            raise ValueError("Selective ingress requires original unaligned parking and no lane rejoin")
        goals = [fixed[i - 1] for i in pending]
        if not goals or goals[-1] != park["pose"]:
            goals.append(park["pose"])
        raw = dict(passes=list(pending), goals=goals, harvest=park)
        selected, attempts = check_stop(start, raw)
        choices.append(dict(sites=park["sites"], request=park["pose"], pending=list(pending),
                            attempts=attempts, admitted=selected is not None))
        if selected is not None:
            admitted.append(selected)
            start = selected["goals"][-1]
            pending.clear()
    finish = None
    if pending:
        goals = [fixed[i - 1] for i in pending]
        finish = check_finish(start, goals)
        if finish["native"]["accepted"]:
            admitted.append(dict(passes=list(pending), goals=goals, harvest=None))
        else:
            return None, choices, finish
    if not any(row["harvest"] for row in admitted):
        return None, choices, finish
    return admitted, choices, finish


def run(campaign, source, output):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Use the private planning environment")
    plan, _ = load_plan(source, allow_unloading=True)
    if plan.get("unload_mode") != UNLOAD_MODE or "teacher_hints" in plan:
        raise ValueError("Use the original simulation-only route before sealing its approach hints")
    grid = Grid.read(Path(plan["full_map"]))
    nav = Path(plan["source"]) / "rdk/nav2.yaml"
    config = campaign / "nav2_planning.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]
                           ["ros__parameters"]["footprint"])
    inputs = plan["inputs"] | fingerprints([source, config, nav, grid.path, grid.image_path, Path(__file__)])
    require_hashes(inputs)
    output.mkdir(parents=True, exist_ok=False)
    with contextmanager(planner)(grid, config, plan["start"], output) as ask:
        def check_finish(start, goals):
            path, status, duration = ask(start, goals)
            return dict(start=start, goals=goals, path=path, planning_wall_s=duration,
                        native=path_check(path, status, goals))

        def check_stop(start, leg):
            attempts = []
            for distance in LENGTHS_M:
                try:
                    candidate = add_lead_in(leg, distance, grid, footprint)
                except ValueError as error:
                    attempts.append(dict(length_m=distance, reason=str(error)))
                    continue
                measured = check_finish(start, candidate["goals"])
                tail = None
                if measured["native"]["accepted"]:
                    tail = terminal_alignment(measured["path"], leg["harvest"]["pose"], grid, footprint)
                attempts.append(measured | dict(length_m=distance, lead_in=tail))
                if tail is not None and tail["accepted"]:
                    return candidate, attempts
            return None, attempts

        legs, choices, finish = qualify_legs(plan, check_stop, check_finish)
    require_hashes(inputs)
    receipt = output / "ingress_preflight.json"
    save(receipt, dict(inputs=inputs, admitted=bool(legs), choices=choices, finish=finish,
                       scope="Original route and static planner only. Unadmitted optional pickups remain pending."))
    if legs:
        destination = output / "capture_pass.json"
        save(destination, plan | dict(legs=legs, inputs=inputs | fingerprints([receipt])))
        load_plan(destination, allow_unloading=True)
    print(json.dumps(dict(admitted=bool(legs), retained=[s for r in choices if r["admitted"] for s in r["sites"]],
                          deferred=[s for r in choices if not r["admitted"] for s in r["sites"]])), flush=True)
    return bool(legs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "source", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    if not run(args.campaign, args.source, args.output):
        raise SystemExit(1)
