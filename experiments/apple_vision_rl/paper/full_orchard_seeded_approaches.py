"""Recheck the same stem from departure-safe parks using checked IK seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .anchored_reach import planning_session, transport_angle
from .approach_capture import fingerprints, require_hashes
from .chain_oracle import NoPlan, PREGRASP_DISTANCE, frame_at_grasp, state
from .full_orchard_arm_preflight import local_fruit
from .full_orchard_axial_capture import DEFAULT_M, DEPTH_SCHEMA, STAGE_PASS, inside_stem
from .full_orchard_ground_parks import SCHEMA as GROUND
from .joint_stations import read, save
from .orchard_tool_clearance import SCHEMA as TOOL, approach_frames
from .park_reach_search import Wood


def base_seeds(ik, original_start, alternatives):
    def solve(xyz, quat, start):
        if start is not original_start:
            return ik(xyz, quat, start)
        for initial in alternatives:
            try:
                return ik(xyz, quat, initial)
            except NoPlan:
                continue
        return ik(xyz, quat, start)

    return solve


def recorded_seeds(episode, site):
    from agribot_hil_apple.arm_preflight import FINGERS, JOINTS, STOW

    receipt = episode/"accepted.json"
    accepted = read(receipt)
    require_hashes(accepted["inputs"])
    if accepted["site"] != site or accepted["steps"] != 9:
        raise ValueError("Supply a witnessed pickup of this same original fruit")
    seeds, raw = [], [Path(accepted["raw"])/f"step_{i:02d}.npz" for i in (1, 2)]
    for path in raw:
        with np.load(path, allow_pickle=False) as sample:
            if list(sample["joint_names"]) != JOINTS+FINGERS or sample["joint_positions"].shape != (8,):
                raise ValueError("Unexpected original arm joint ordering")
            q = sample["joint_positions"][:6]
            if not np.isfinite(q).all() or np.linalg.norm(sample["base_in_world"][:3]-np.asarray(accepted["actual_base_in_world"][:3])) > .015:
                raise ValueError("A seed must come from a stationary original capture")
            seeds.append(state([*q, *STOW[6:]]))
    return seeds, accepted["inputs"] | fingerprints([receipt, *raw])


def angles_by_depth(candidates, socket):
    if not candidates:
        raise ValueError("The retained stock fruit needs at least one tool direction to retry")
    _, _, directions, _ = approach_frames(socket, candidates)
    grouped = defaultdict(list)
    for (depth, _, _), ray in zip(candidates, directions, strict=True):
        grouped[float(depth)].append(ray.tolist())
    return grouped


def branch_seeds(oracle, old, set_scene):
    seeds = []
    for base in old["park"]["models"][:2]:
        set_scene(base, old["depth_m"])
        for angle in old["angles"]:
            direction, quat = frame_at_grasp(oracle.grasp, oracle.shoulder, oracle.stem, *angle)
            for xyz in (oracle.grasp-PREGRASP_DISTANCE*direction, oracle.grasp):
                try:
                    seeds.append(oracle.ik(xyz, quat, oracle.start))
                except NoPlan:
                    continue
            if seeds:
                return seeds
    return seeds


def trial(oracle, models, set_scene, depth, rays, seeds):
    nominal, arrival, band = models[:3]
    set_scene(arrival, depth)
    choices = {}
    for ray in rays:
        angle = transport_angle(ray, arrival, oracle.grasp, oracle.shoulder, oracle.stem)
        for da,de in ((0.,0.),(-.16,0.),(.16,0.),(0.,-.10),(0.,.10)):
            candidate = (float(np.arctan2(np.sin(angle[0]+da), np.cos(angle[0]+da))), angle[1]+de)
            choices.setdefault(tuple(round(v,4) for v in candidate), candidate)
    checked = []
    set_scene(nominal, depth)
    for angle in choices.values():
        duration = oracle.ik_sec
        try:
            oracle.ik_sec = .072
            first = oracle.check(*angle)
        finally:
            oracle.ik_sec = duration
        results = [dict(base_index=0, base=nominal) | first]
        if first["labels"] == STAGE_PASS:
            for i,base in enumerate((arrival,band),1):
                set_scene(base, depth)
                result = oracle.check(*angle)
                results.append(dict(base_index=i,base=base) | result)
                if result["labels"] != STAGE_PASS:
                    break
            set_scene(nominal, depth)
        proved = len(results)==3 and all(item["labels"]==STAGE_PASS for item in results)
        checked.append(dict(depth_m=depth,angle=angle,stages=results,passed=proved,alternate_seeds=len(seeds)))
        if proved:
            break
    return checked


def run(geometry, atlas, catalogue, depth_book, output, recorded, select=()):
    ground, tool, cat, book = map(read,(geometry,atlas,catalogue,depth_book))
    if ((ground["schema"],tool["schema"],book["schema"])!=(GROUND,TOOL,DEPTH_SCHEMA) or
            ground["bias"]["perturbation"]!=0 or tool["world_source"]!=book["source"] or
            Path(book["source"]).resolve()!=Path(cat["source"]).resolve() or len(book["fixed_waypoints"])!=23 or
            not set(select)<=set(ground["sites"])):
        raise ValueError("Use the original orchard, terrain and full route")
    p = Path(cat["wood_cache"])
    pins = ground["inputs"] | tool["inputs"] | cat["fingerprints"] | book["inputs"] | fingerprints(
        [geometry, atlas, catalogue, depth_book, p, Path(__file__)])
    prepared = {site:recorded_seeds(path, site) for site,path in recorded.items()}
    for _, provenance in prepared.values():
        pins |= provenance
    require_hashes(pins)
    output.mkdir(parents=True, exist_ok=False)
    wood = Wood(read(p))
    stock = {r["site"]:r for r in cat["sites"]}
    lookup = {r["site"]:r for r in tool["records"]}
    actors = set(ground["sites"]) | {s for s in stock if s.startswith("harvest_apple_")}
    artifacts, positives = [], []
    with planning_session(output, cat) as oracle:
        for row in ground["rows"]:
            site = row["site"]
            if select and site not in select:
                continue
            item, directions = stock[site], lookup[site]
            if item["tree"]!=row["tree"] or directions["socket_pose"]!=item["socket_pose"] or directions["tree"]!=item["tree"]:
                raise ValueError("A seed or candidate cannot be transferred to a different fruit")

            def setup(base, depth):
                xyz,faces = wood.near(base)
                oracle.configure(base, xyz, faces.tolist(), local_fruit(cat["sites"], site, base, actors), site)
                oracle.grasp += (depth-DEFAULT_M)*oracle.stem

            options = angles_by_depth(directions["candidates"],item["socket_pose"])
            if site in prepared:
                seeds = prepared[site][0]
                origin = "captured_joint_state"
            else:
                seeds = branch_seeds(oracle,book["ready"][site],setup)
                origin = "earlier_native_park"
            report = []
            by_park = output/site
            by_park.mkdir()
            with patch.object(oracle,"ik",base_seeds(oracle.ik,oracle.start,seeds)):
                for number,park in enumerate(row["atlas_parks"],1):
                    native = []
                    for depth, rays in options.items():
                        if not inside_stem(depth,item["stem_m"]):
                            raise ValueError("Keep the target in the original stem")
                        native.extend(trial(oracle,park["models"],setup,depth,rays,seeds))
                        if native[-1]["passed"]:
                            break
                    record = dict(site=site,park=park,checks=native,seed_origin=origin)
                    report.append(record)
                    piece = by_park/f"park_{number:03d}.json"
                    save(piece,record)
                    artifacts.append(piece)
                    print(json.dumps(dict(site=site,park=number,approaches=len(native),passed=bool(native[-1]["passed"]))),flush=True)
                    if native and native[-1]["passed"]:
                        positives.append(record)
                        break
            path = output/f"{site}.json"
            save(path,dict(results=report,seed_joint_options=[list(s.joint_state.position) for s in seeds]))
            artifacts.append(path)
            print(json.dumps(dict(site=site,parks=len(report),approaches=sum(len(r["checks"]) for r in report),
                                  passed=any(r["site"]==site for r in positives))),flush=True)
    require_hashes(pins)
    save(output/"evidence.json",dict(inputs=pins|fingerprints(artifacts),results=positives,
         scope="Collision-checked native plans, not witnessed motion. Historical IK seeds do not modify driver or geometry."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("geometry","atlas","catalogue","depth-book","output"):
        parser.add_argument("--"+field,type=lambda value:Path(value).resolve(),required=True)
    parser.add_argument("--recorded",nargs=2,metavar=("SITE","EPISODE"),action="append",default=[])
    parser.add_argument("--site",action="append",default=[])
    a = parser.parse_args()
    run(a.geometry,a.atlas,a.catalogue,a.depth_book,a.output,{site:Path(p).resolve() for site,p in a.recorded},a.site)
