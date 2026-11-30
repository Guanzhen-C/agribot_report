"""Search terrain-conditioned stationary orchard poses with exact manipulation checks."""

import argparse
from collections import Counter
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .anchored_reach import anchor_vector, planning_session, setup, transport_angle
from .catalog import file_hash
from .joint_stations import LEG_M, WOOD_BAND, displacement, footprint_rectangle, read, save
from .mobile_map import Grid
from .terrain_arrival import support_plane
from .terrain_replay import WHEELS, registered_mesh


SCHEMA = "orchard-local-reach-envelope-v1"
SEARCH_ANGLES = ((0., -.2), (.3, -.2), (-.3, -.2), (.6, -.2), (-.6, -.2), (1.2, -.2), (-1.2, -.2),
                 (0., -.4), (1.55, -.25), (-1.55, -.25), (1.9, -.2), (-1.9, -.2), (.85, -.45), (-.85, -.45))


def wheel_offset(vehicle):
    model = ET.parse(vehicle).find("model[@name='hil_ackermann']")
    offsets = []
    for name in WHEELS:
        wheel = model.find(f"link[@name='{name}']")
        center = list(map(float, wheel.findtext("pose").split()))
        shape = wheel.find("collision[@name='wheel_collision']")
        xyz_rpy = list(map(float, shape.findtext("pose").split()))
        if (not np.allclose(xyz_rpy[:3], 0.) or not np.allclose(center[3:], 0.) or
                not np.allclose(xyz_rpy[3:], [math.pi/2, 0., 0.])):
            raise ValueError("Unexpected native wheel contact geometry")
        offsets.append(float(shape.findtext("geometry/cylinder/radius"))-center[2])
    if np.ptp(offsets) > .002:
        raise ValueError("The recorded wheels have inconsistent bottom heights")
    return float(np.median(offsets))


def local_xy(values, yaw):
    return Rotation.from_euler("z", yaw).apply([*values, 0.])[:2]


def park_residual(ground, wheels, static_offset, job, measured):
    roll, pitch, yaw = Rotation.from_quat(measured[3:]).as_euler("xyz")
    height, surface_roll, surface_pitch = support_plane(ground, wheels, *measured[:2], yaw)
    xy = local_xy(np.subtract(measured[:2], job[:2]), -job[2])
    return [*xy, measured[2]-height-static_offset, roll-surface_roll, pitch-surface_pitch,
            math.remainder(yaw-job[2], math.tau)]


def model_pose(ground, wheels, static_offset, park, residual):
    xy = np.asarray(park[:2])+local_xy(residual[:2], park[2])
    yaw = math.remainder(park[2]+residual[5], math.tau)
    height, roll, pitch = support_plane(ground, wheels, *xy, yaw)
    q = Rotation.from_euler("xyz", [roll+residual[3], pitch+residual[4], yaw]).as_quat().tolist()
    return [*xy.tolist(), float(height+static_offset+residual[2]), *q]


def commands(named, fruit, grid, footprint, size):
    center = np.asarray(fruit[:2])
    raw = [list(p) for p in named]
    for ref in named:
        for along, side, heading in itertools.product((-.21, -.14, -.07, 0., .07, .14, .21),
                                                       (-.075, 0., .075), (-17, 0, 17)):
            xy = np.asarray(ref[:2])+local_xy((along, side), ref[2])
            raw.append([*xy.tolist(), math.remainder(ref[2]+math.radians(heading), math.tau)])
    for degree, forward, lateral in itertools.product(range(-30, 31, 15), (.28, .36, .47, .57), (.19, .29, .39, -.19, -.29, -.39)):
        for turned in (0, 180):
            yaw = math.remainder(math.radians(degree+turned), math.tau)
            xy = center-local_xy((forward, lateral), yaw)
            raw.append([*xy.tolist(), yaw])
    park_hull = footprint_rectangle(footprint, .045)
    route_hull = footprint_rectangle(footprint, .045, LEG_M, LEG_M)
    accepted, keys = [], set()
    for p in raw:
        key = tuple(round(f, 3) for f in p)
        if key in keys or not grid.covers_footprint(p, park_hull):
            continue
        keys.add(key)
        local = local_xy(center-p[:2], -p[2])
        skill = abs(local[0]-.44)+abs(abs(local[1])-.26)
        reason = any(np.allclose(p, x, atol=1e-6) for x in named)
        accepted.append(dict(park=p, priority=float(skill), route_clear=grid.covers_footprint(p, route_hull), original=reason))
    accepted.sort(key=lambda r: (not r["original"], r["priority"]+.07*int(not r["route_clear"]), r["park"]))
    if len(accepted) <= size:
        return accepted, len(accepted)
    # Give coverage to different body headings and approach sides; don't keep nearly identical cells.
    shortlist = accepted[:sum(r["original"] for r in accepted)]
    for row in accepted[len(shortlist):]:
        x, y, yaw = row["park"]
        if all(math.hypot(x-p["park"][0], y-p["park"][1]) >= .105 or
               abs(math.remainder(yaw-p["park"][2], math.tau)) >= .29 for p in shortlist):
            shortlist.append(row)
            if len(shortlist) == size:
                return shortlist, len(accepted)
    return shortlist, len(accepted)


class Wood:
    def __init__(self, mesh):
        self.vertices = np.asarray(mesh["vertices_in_world"])
        self.triangles = np.asarray(mesh["triangles"])
        faces = self.vertices[self.triangles]
        self.lo, self.hi = faces.min(axis=1), faces.max(axis=1)

    def near(self, base):
        low = np.r_[np.asarray(base[:2])-1.45, -.25]
        high = np.r_[np.asarray(base[:2])+1.45, 1.70]
        faces = self.triangles[np.all(self.hi >= low, axis=1) & np.all(self.lo <= high, axis=1)]
        if not len(faces):
            raise ValueError("No native wood geometry inside the local planning window")
        indexes, shape = np.unique(faces, return_inverse=True)
        return self.vertices[indexes], shape.astype(np.uint32).reshape(-1, 3)


def warm_attempt(oracle, angle, seed):
    from .chain_oracle import NoPlan, finish_state, frame_at_grasp
    from .chain_sweep import PREGRASP_DISTANCE

    direction, quat = frame_at_grasp(oracle.grasp, oracle.shoulder, oracle.stem, *angle)
    staging = oracle.grasp-PREGRASP_DISTANCE*direction
    labels, details, calls = [None]*4, {}, sum(oracle.calls.values())
    error_step = "stowed"
    if not oracle.start_valid:
        return dict(labels=[0, None, None, None], details=dict(step=error_step, contacts=oracle.start_contacts))
    try:
        error_step = "seeded_grasp_ik"
        goal = oracle.ik(oracle.grasp, quat, seed)
        error_step = "seeded_staging_ik"
        staged = oracle.ik(staging, quat, goal)
        error_step = "checked_approach"
        traj = oracle.trajectory(oracle.start, staged)
        close = oracle.cartesian(finish_state(traj, oracle.start), oracle.grasp, quat)
        labels[0] = 1
        error_step = "loaded_task"
        oracle._loaded(close, direction, quat, labels, details)
    except NoPlan as exc:
        labels[labels.index(None)] = 0
        details.update(step=error_step, error=str(exc))
    return dict(labels=labels, details=details, planning_calls=sum(oracle.calls.values())-calls)


def warm_replay(oracle, cases, previous):
    from .chain_oracle import NoPlan, finish_state
    from .chain_sweep import PREGRASP_DISTANCE

    rows = []
    for case in cases:
        prior = [r for r in previous if r["id"] == case["id"]]
        for item in prior:
            setup(oracle, case, case["fixed"])
            current = oracle.check(*item["angle"])
            if current["labels"] != [1]*4:
                rows.append(dict(id=case["id"], angle=item["angle"], status="nominal_repeat_failed"))
                continue
            trajectory, _, axis, q = oracle.last_staging
            try:
                nominal = oracle.cartesian(finish_state(trajectory, oracle.start), oracle.grasp, q)
            except NoPlan as exc:
                rows.append(dict(id=case["id"], angle=item["angle"], status="no_seed", reason=str(exc)))
                continue
            setup(oracle, case, case["observed"])
            angle = transport_angle(item["world_direction"], case["observed"], oracle.grasp, oracle.shoulder, oracle.stem)
            trials = [warm_attempt(oracle, angle, nominal) for _ in range(3)]
            rows.append(dict(id=case["id"], nominal_angle=item["angle"], angle=angle, status="queried",
                             world_direction=item["world_direction"], trials=trials,
                             passes=sum(r["labels"] == [1]*4 for r in trials)))
    return rows


def screen_one(oracle, base, wood, case, angles):
    from .chain_oracle import NoPlan, frame_at_grasp, state

    v, f = wood.near(base)
    oracle.start = state(case["joints"])
    oracle.configure(base, v, f, case["fruits"], case["target"])
    if not oracle.start_valid:
        return dict(state_valid=False, contacts=oracle.start_contacts, checks=[])
    rows = []
    for a, e in angles:
        _, q = frame_at_grasp(oracle.grasp, oracle.shoulder, oracle.stem, a, e)
        original = oracle.ik_sec
        oracle.ik_sec = .08
        try:
            oracle.ik(oracle.grasp, q, oracle.start)
        except NoPlan as exc:
            rows.append(dict(angle=[a, e], stage="terminal_ik", error=str(exc)))
            continue
        finally:
            oracle.ik_sec = original
        checked = oracle.check(a, e)
        row = dict(angle=[a, e], stage="full", world_direction=anchor_vector(base, oracle.grasp, oracle.shoulder,
                   oracle.stem, a, e).tolist(), **checked)
        rows.append(row)
        if checked["labels"] == [1]*4:
            return dict(state_valid=True, checks=rows, passed=row)
    return dict(state_valid=True, checks=rows)


def certify(oracle, base, wood, case, hint):
    from .chain_oracle import state

    v, f = wood.near(base)
    oracle.start = state(case["joints"])
    oracle.configure(base, v, f, case["fruits"], case["target"])
    a = transport_angle(hint, base, oracle.grasp, oracle.shoulder, oracle.stem)
    return dict(pose=base, angle=a, **oracle.check(*a))


def run(args):
    replay = read(args.replay/"protocol.json")
    anchors = read(args.anchors)
    catalog, registered = read(args.catalogue), read(args.geometry)
    grid = Grid.read(Path(registered["full_map"]))
    source = Path(catalog["source"])
    if (file_hash(grid.path), file_hash(grid.image_path)) != (registered["map_yaml_sha256"], registered["map_image_sha256"]):
        raise ValueError("Do not change the registered orchard map")
    terrain_file, ground, wheels = registered_mesh(source/"world.sdf", source/"vehicle.sdf")
    wheel_clearance = wheel_offset(source/"vehicle.sdf")
    forest = read(Path(catalog["wood_cache"]))
    pixels, _ = grid.collision_projection(forest["vertices_in_world"], forest["triangles"], WOOD_BAND)
    grid = replace(grid, pixels=pixels)
    wood = Wood(forest)
    fit = [park_residual(ground, wheels, wheel_clearance, c["park"], c["observed"])
           for c in replay["jobs"] if c["split"] != "test"]
    median = np.median(fit, axis=0)
    variants = [np.asarray(fit[i]) for i in (np.argmin(np.asarray(fit)[:, 2]), np.argmax(np.asarray(fit)[:, 2]))]
    cases = [j for j in replay["jobs"] if j["split"]=="test"]
    jobs = []
    for tree in sorted({j["tree"] for j in cases}):
        jobs_for_tree = [j for j in cases if j["tree"] == tree]
        target = jobs_for_tree[0]
        fruit, = [f["socket_pose"] for f in target["fruits"] if f["site"] == target["target"]]
        selected, legal = commands([p["park"] for p in jobs_for_tree], fruit, grid, registered["footprint"], args.poses)
        jobs.append(dict(case=target, candidates=selected, legal_geometry_count=legal))
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = (args.replay/"protocol.json", args.anchors, args.catalogue, args.geometry, terrain_file,
              source/"vehicle.sdf", grid.path, grid.image_path, Path(catalog["wood_cache"]), Path(__file__))
    save(args.output/"protocol.json", dict(schema=SCHEMA, jobs=jobs, native_angles=SEARCH_ANGLES, calibration_bias=fit,
         calibration_median=median.tolist(), perturbations=[v.tolist() for v in variants], wheel_clearance_m=wheel_clearance,
         inputs={str(p.resolve()): file_hash(p) for p in inputs},
         scope="Diagnostic search on already visited trees, no commands or trial success. Perturbations are limited witnessed residuals."))
    totals = []
    with planning_session(args.output, catalog) as oracle:
        warm = warm_replay(oracle, cases, anchors["results"])
        save(args.output/"warm_start.json", dict(trials=warm))
        print(json.dumps(dict(warm=[dict(id=r["id"], state=r["status"], wins=r.get("passes")) for r in warm])), flush=True)
        for job in jobs:
            case = job["case"]
            rows = []
            for i, candidate in enumerate(job["candidates"]):
                base = model_pose(ground, wheels, wheel_clearance, candidate["park"], median)
                detail = screen_one(oracle, base, wood, case, SEARCH_ANGLES)
                record = candidate | dict(index=i, predicted=base, **detail)
                if "passed" in detail:
                    proof = []
                    for variant in variants:
                        shifted = model_pose(ground, wheels, wheel_clearance, candidate["park"], variant)
                        angle_yaw = Rotation.from_quat(shifted[3:]).as_euler("xyz")[2]
                        if grid.covers_footprint([*shifted[:2], angle_yaw], footprint_rectangle(registered["footprint"], .045)):
                            proof.append(certify(oracle, shifted, wood, case, detail["passed"]["world_direction"]))
                        else:
                            proof.append(dict(pose=shifted, reason="footprint veto"))
                    record.update(variants=proof, variant_plans=sum(p.get("labels")==[1]*4 for p in proof))
                rows.append(record)
                if "passed" in record:
                    print(json.dumps(dict(tree=case["tree"], candidate=i, park=candidate["park"],
                          angle=record["passed"]["angle"], passes=record["variant_plans"])), flush=True)
            rank = sorted([r for r in rows if "passed" in r], key=lambda r: (-r["variant_plans"], not r["route_clear"], r["priority"]))
            results = dict(tree=case["tree"], site=case["site"], attempted=len(rows), candidates=rows,
                           qualified=len(rank), best=rank[0] if rank else None)
            save(args.output/f"{case['site']}.json", results)
            totals.append({k: results[k] for k in ("tree", "site", "attempted", "qualified", "best")})
            print(json.dumps(dict(tree=case["tree"], attempted=len(rows), qualified=len(rank),
                terminal_hits=sum(c["stage"]=="full" for r in rows for c in r["checks"]))), flush=True)
    save(args.output/"summary.json", dict(results=totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "anchors", "catalogue", "geometry", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--poses", type=int, choices=range(6, 41), default=18)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
