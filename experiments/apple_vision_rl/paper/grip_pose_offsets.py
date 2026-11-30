"""Register map-clear held-out pose perturbations without consulting grasp results."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .catalog import file_hash
from .grip_capture import SCHEMA
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid
from .paired_collect import shifted


# Fixed perturbation order: long enough to be distinct, but still a neighborhood test.
SHIFTS = ((.10, 0., 0.), (-.10, 0., 0.), (0., .10, 0.), (0., -.10, 0.),
          (.075, .05, .13), (.075, -.05, -.13), (-.075, .05, .13), (-.075, -.05, -.13),
          (0., 0., .20), (0., 0., -.20))


def offsets(base, grid, footprint):
    for index, delta in enumerate(SHIFTS):
        pose = shifted(base, *delta)
        if grid.covers_footprint(pose, footprint):
            return index, pose
    return None, list(base)


def register(args):
    initial = args.primary / "protocol.json"
    plan, geom = read(initial), read(args.geometry)
    if (plan["schema"] != SCHEMA or plan["inputs"].get(str(args.geometry.resolve())) != file_hash(args.geometry) or
            any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items())):
        raise ValueError("Map-only supplement must use the same pinned station geometry")
    wood = read(Path(read(Path(plan["catalogue"]))["wood_cache"]))
    original = Grid.read(Path(geom["full_map"]))
    grid = replace(original, pixels=original.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)[0])
    hull = footprint_rectangle(geom["footprint"], geom["padding_m"])
    rows = []
    for job in plan["rows"]:
        if job["split"] != "test" or job["index"] != 0:
            continue
        index, pose = offsets(job["park"], grid, hull)
        rows.append(job | dict(id=job["site"]+"_mapshift", index=2, park=pose, source_nominal=job["park"],
                    footprint_clear=index is not None, route_clear=False, shift_index=index))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", plan | dict(rows=rows, primary=str(initial.resolve()), perturbations=SHIFTS,
         scope="Additional held-out tests registered by footprint alone before policy rollout. Stationary; no arm or view outcome used. Primary blocked offsets are unchanged.",
         inputs=plan["inputs"] | {str(p.resolve()): file_hash(p) for p in (initial, Path(__file__))}))
    print(json.dumps(dict(registered=len(rows), map_clear=sum(r["footprint_clear"] for r in rows),
                          shifts={r["site"]: r["shift_index"] for r in rows})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "geometry", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    register(parser.parse_args())


if __name__ == "__main__":
    main()
