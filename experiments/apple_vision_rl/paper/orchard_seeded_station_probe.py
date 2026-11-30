"""Validate alternate numerical seeds on measured original stations and actual known controls."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..parked_scene import MountedArm
from . import orchard_observed_station_atlas as atlas
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .park_reach_search import SEARCH_ANGLES, Wood


def seeds(plant, q, xyz):
    bearing = float(np.arctan2(xyz[1], xyz[0]))
    guesses = [q, (bearing,-.4,1.5,0.,.7,0.), (bearing,.8,1.8,0.,-1.1,0.),
               (bearing,-.6,.6,.2,1.4,0.), (bearing,.7,2.4,1.1,-1.5,-.65),
               (bearing-.23,.35,1.85,-1.3,1.25,.7)]
    for guess in guesses:
        yield np.clip(guess,plant.lower+1.e-7,plant.upper-1.e-7)


def seeded_ik(oracle, plant, xyz, quaternion, start):
    from .chain_oracle import NoPlan, state

    desired = Rotation.from_quat(quaternion)
    xyz = np.asarray(xyz)
    initial = np.asarray(start.joint_state.position)
    collision_count = 0
    for hint in seeds(plant, initial[:6], xyz):
        try:
            values = plant.solve(xyz, desired, hint)
        except (RuntimeError, ValueError):
            continue
        guess = state([*values,*initial[6:]])
        if not oracle.valid(guess).valid:
            collision_count += 1
            continue
        p, r = oracle.fk(guess)
        if np.linalg.norm(p-xyz) < .00035 and (r*desired.inv()).magnitude() < .003:
            return guess
    raise NoPlan(f"No stock-bounded seeded IK with native FK and collision validity; collision solutions={collision_count}")


def run(previous, known, out, limit):
    cfg_path = previous/"protocol.json"
    cfg = read(cfg_path)
    cfile = Path(cfg["catalogue"])
    catalog = read(cfile)
    plant = MountedArm(ET.parse(Path(catalog["source"])/"vehicle.urdf").getroot())
    forest = Wood(read(Path(catalog["wood_cache"])))
    stock = {r["site"] for r in catalog["sites"] if r["site"].startswith("harvest_apple_")}
    idx = {r["site"]:r for r in catalog["sites"]}
    pins = cfg["inputs"] | fingerprints([cfg_path, cfile, Path(__file__), *known])
    control = []
    for evidence in known:
        val = read(evidence)
        physical = evidence.parent/"physical_pick.json"
        receipt = read(physical)
        if receipt["site"] != val["site"] or len(receipt["tray_positions"])!=5:
            raise ValueError("Use actual original verified deposits as positive controls")
        require_hashes(val.get("signed",val.get("inputs",{}))|receipt["evidence"])
        pins.update(fingerprints([physical,evidence.parent/"harvest.json"]))
        observations = read(evidence.parent/"harvest.json")["events"]
        preferred = [e["angle"] for e in observations if e["event"]=="grasp_rehearsed_with_loaded_path"]
        if not preferred:
            plan = read(evidence.parent/"physical_trial_plan.json")
            preferred = [plan["angle"]]
        pose = receipt["base_in_world"]
        control.append(dict(site=val["site"],tree=idx[val["site"]]["tree"],preferred=preferred,
            stops=[dict(base=pose,park=[*pose[:2],float(Rotation.from_quat(pose[3:]).as_euler("xyz")[-1])],
                source_site=val["site"],proof=str(physical),witness="confirmed_control",arc_m=0.,measurement_gap_m=0.)]))
    require_hashes(pins)
    out.mkdir(parents=True,exist_ok=False)
    tasks = [*control,*cfg["candidates"][:limit]]
    save(out/"protocol.json",dict(inputs=pins,catalogue=str(cfile),controls=[r["site"] for r in control],
        candidates=[r["site"] for r in tasks[len(control):]],scope="Native planning, never physical custody evidence."))
    records, files = [],[]
    with atlas.planning_session(out,catalog) as oracle:
        def ik(xyz, attitude, actual):
            return seeded_ik(oracle, plant, xyz, attitude, actual)

        with patch.object(oracle,"ik",ik):
            for row in tasks:
                site, check = row["site"],[]
                for park in row["stops"]:
                    base = park["base"]
                    xyz,faces = forest.near(base)
                    oracle.configure(base,xyz,faces.tolist(),atlas.local_fruit(catalog["sites"],site,base,stock|{site}),site)
                    candidates = list(dict.fromkeys([*map(tuple,row.get("preferred",[])),*SEARCH_ANGLES]))[:8]
                    attempts = []
                    if oracle.start_valid:
                        for angle in candidates:
                            result = oracle.check(*angle)
                            attempts.append(dict(angle=angle,**result))
                            if result["labels"]==[1,1,1,1]:
                                break
                    found = bool(attempts and attempts[-1]["labels"]==[1,1,1,1])
                    witness=dict(pose=park["park"],arc_m=park["arc_m"],source_pick=park["source_site"],
                                 parked_proof=park["proof"],source=park["witness"])
                    check.append(dict(state=("complete_chain_found" if found else "unresolved_in_seeded_planning_budget"),
                        angle=attempts[-1]["angle"] if found else None, park=witness, checked=attempts, estimated_base=base,
                        measurement_gap_m=park["measurement_gap_m"],perturbations_passing=0))
                ok=[r for r in check if r["state"]=="complete_chain_found" and r["measurement_gap_m"]<=1.]
                doc=dict(site=site,tree=row["tree"],parks=check,passing=ok,positive_control=row in control)
                receipt=out/f"station_{len(records)+1:03d}.json"
                save(receipt,doc)
                records.append(doc); files.append(receipt)
                print(json.dumps(dict(site=site,positive_control=row in control,passing=len(ok),
                    first=Counter(a["labels"][0] for r in check for a in r["checked"]))),flush=True)
    require_hashes(pins)
    save(out/"arm_preflight.json",dict(schema=atlas.NATIVE,inputs=pins|fingerprints(files),results=records,
        scope="Exact stock collision and kinematics checks; no missing result proves an original apple cannot be picked."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("previous","output"):
        parser.add_argument("--"+key,type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument("--known",type=lambda p:Path(p).resolve(),action="append",required=True)
    parser.add_argument("--limit",type=int,choices=range(1,41),default=20,metavar="1..40")
    a=parser.parse_args()
    run(a.previous,a.known,a.output,a.limit)
