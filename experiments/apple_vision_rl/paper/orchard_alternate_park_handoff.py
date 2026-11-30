"""Pre-register different vehicle headings at the same visually designated fruit."""

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from . import orchard_capture_reserve_study as reserve, orchard_deferred_view_observations as side
from . import orchard_guarded_mobile as mobile, orchard_terrain_spawn_diagnostic as terrain
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_clearance_policy_pair import compile_case
from .orchard_oblique_mobile import METHOD, out_path


SCHEMA = "alternate-park-pregrasp-policy-comparison-v59"
LAYOUT = "central_leader"
ROLES = ("geometry", "learned")
DISTINCT_RAD = math.pi/6


def yaw_distance(a,b):
    return abs(math.remainder(a[2]-b[2],math.tau))


def roster(rows,original):
    chosen = []
    suitable = (r for r in rows if r["eligible"] and yaw_distance(r["pose"],original)>=DISTINCT_RAD)
    for row in sorted(suitable,key=lambda k:(-k["common"],-k["clear_mm"],k["park"])):
        if any(yaw_distance(row["pose"],p["pose"])<DISTINCT_RAD for p in chosen):
            continue
        chosen.append(row)
        if len(chosen)==2:
            break
    return chosen


def freeze(prior,held,clearance,center,optics,weights,out):
    lock,route_proof = prior/"protocol.json",read(clearance)
    source = read(lock)
    old = source["jobs"][0]
    h = out_path(old)/"scene"
    before = read(h/"terrain_spawn.json")["before"]
    world = h/"world.sdf"
    car = ET.parse(world).find("world/model[@name='hil_ackermann']")
    tree,site = old["tree"],old["site"]
    root = held/LAYOUT/"evaluation"
    original,assay = root/"nominations.json",root/"verified.json"
    p,q = read(original),read(assay)
    design, = [r for r in p["rows"] if (r["tree"],r["site"])==(tree,site)]
    maps = {r["park"]:r for r in route_proof["rows"]}
    signed = source["inputs"]|p["inputs"]|q["inputs"]|route_proof["inputs"]|fingerprints(
        [Path(__file__),lock,h/"terrain_spawn.json",world,original,assay,clearance,center,optics,weights])
    rows = []
    for park,d in design["parks"].items():
        shown,road = q["parks"][park],maps[park]
        if (road["layout"],road["tree"],road["site"],shown["tree"],shown["site"],shown["park"])!=(
                LAYOUT,tree,site,tree,site,d["park"]):
            raise ValueError("Do not mix different routes or fruit poses")
        proof = Path(shown["arm_proof"])
        a = read(proof)
        count = len(a["common_direction_ids"])
        signed |= fingerprints([proof])
        start = d["ingress"]["selected"]["path"][0]
        asset,wheels = terrain.wheel_clearance(world,car,[*start[:2],before[2],*before[3:5],start[2]])
        signed |= fingerprints([asset])
        move = before[2]-terrain.corrected_height(wheels)
        height_ok = (.045<=move<=terrain.LARGEST_CORRECTION_M and min(w["drop_m"] for w in wheels)>=.07)
        enough_clear = road["both_legs_clear_mm"] >= math.ceil(road["development_residual_example_mm"])
        rows.append(dict(park=park,pose=d["park"],common=count,clear_mm=road["both_legs_clear_mm"],
                         start=start,spawn_reduction_m=move,spawn_in_envelope=height_ok,
                         approach_bank=shown["robust_joint"],road=enough_clear,
                         eligible=(height_ok and shown["robust_joint"] and enough_clear and count>=2)))
    chosen = roster(rows,source["park"])
    if not chosen:
        raise ValueError("No alternate park has a matched perception, approach, terrain and route certificate")
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    study_reports = []
    for i,row in enumerate(chosen):
        here = out/row["park"]
        recipe = dict(tree=tree,site=site,layout=LAYOUT,chosen=row)
        t, = compile_case(here,held,recipe,assay,q,signed,center,optics,weights,(METHOD,))
        old_branch = Path(t["branch"])
        folder = Path(f"tree_{tree:03d}")/METHOD
        c0,h0,t0 = [read(f) for f in (old_branch/"comparison.json",old_branch/folder/"cohort.json",
                                      old_branch/folder/"trial.json")]
        trial, = t0["trials"]
        g = Path(trial["guard"])
        route = Path(read(g)["screening"])
        spec, = read(route)["rows"]
        fitted = c0["inputs"]|t0["inputs"]|signed|fingerprints([route,g])
        if trial["park"]!=row["pose"] or spec["ingress"]["selected"]["path"][0]!=row["start"]:
            raise ValueError("A different path has been compiled for the selected park")
        jobs = []
        for role in ROLES[::(1 if i==0 else -1)]:
            branch = here/f"plus_{role}"/"fresh_front"
            (branch/folder).mkdir(parents=True)
            c,a,b = branch/"comparison.json",branch/folder/"cohort.json",branch/folder/"trial.json"
            save(c,c0|dict(inputs=fitted,guarded_profile="plus",guarded_role=role,guarded_schema=mobile.SCHEMA,
                           camera_reserve_s=source["camera_reserve_s"],camera_reserve_schema=reserve.SCHEMA,
                           deferred_view_schema=side.SCHEMA,observation_arm="deferred_depth"))
            save(a,h0)
            save(b,t0|dict(inputs=fitted|fingerprints([c,a])))
            jobs.append(old|dict(id=f"plus_{role}",role=role,arm="sole_path",branch=str(branch),
                                 inputs=fingerprints([c,a,b])))
        protocol = here/"protocol.json"
        save(protocol,source|dict(inputs=fitted,jobs=jobs,park=row["pose"],route=str(route),
             park_schema=SCHEMA,park_id=row["park"],scope="Same fruit, new registered parking heading, both policies "
             "share the exact route/contact rules. The controlled twig is placed relative to each measured stage."))
        study_reports.append(dict(park=row["park"],protocol=str(protocol),inputs=fingerprints([protocol])))
    save(out/"registry.json",dict(schema=SCHEMA,inputs=signed,tree=tree,site=site,original=source["park"],
         included=[r["park"] for r in chosen],rows=rows,studies=study_reports))
    print(json.dumps(dict(selected=[(r["park"],r["common"]) for r in chosen])),flush=True)


def prepared(out):
    book = read(out/"registry.json")
    require_hashes(book["inputs"])
    for row in book["studies"]:
        require_hashes(row["inputs"])
        p = Path(row["protocol"])
        if read(p)["park_schema"]!=SCHEMA:
            raise ValueError("Do not introduce an unregistered parking change")
        yield p.parent


def audit(root,out):
    rows,signed = [],fingerprints([root/"registry.json",Path(__file__)])
    for case in prepared(root):
        # The basic closure evidence includes all live boundaries; no need to re-run the offline VLA.
        terrain.audit(case,case/"audited")
        v = case/"audited"/"verified.json"
        q = read(v)
        rows.extend(r|dict(park_id=case.name) for r in q["rows"])
        signed |= q["inputs"]|fingerprints([v,case/"audited/spawn_verified.json"])
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"verified.json",dict(rows=rows,inputs=signed,scope=SCHEMA))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","held","clearance","center","optics","weights","output"):
        parser.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    parser.add_argument("--job")
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.held,a.clearance,a.center,a.optics,a.weights,a.root)
    elif a.command=="batch":
        mobile.__spec__ = __spec__
        for case in prepared(a.root):
            mobile.batch(case)
    elif a.command=="run":
        if read(a.root/"protocol.json")["park_schema"]!=SCHEMA:
            raise RuntimeError("Use the enrolled alternate-park protocol")
        reserve.run(a.root,a.job)
    else:
        audit(a.root,a.output)
