"""Collect independent stow-to-tray demonstrations without running the mobile base."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from ..continuous_chunk import HORIZON, PERIOD_NS
from ..continuous_dataset import read_windows
from . import full_orchard_retimed_header_capture as headers, orchard_orbit_carry_probe as orbit
from . import orchard_physical_pick as physical
from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid


SCHEMA = "original-orchard-independent-stow-to-box-v1"
STOW = np.array([0., 0., 1.57, 0., 0., 0., .0089, .0089])
TRAIN_PARK_VARIANTS = ((.025, 0., 0.), (-.025, .014, .035), (0., -.022, -.04), (.036, .025, .04))
NATIVE_STAGES = ("continuous_bilateral_dwell", "intentional_tray_release_command", "fruit_deposited_in_physics", "arm_stowed")


def source_pose(reference, site):
    original = read(reference)
    if original["site"] != site:
        raise ValueError("A previously observed parking pose was associated with another fruit")
    run = reference.parents[2]
    snapshot = run.parent/"verified_snapshot.json"
    if not snapshot.is_file():
        return None
    if not any(row["run"]==str(run) and row["state"]=="complete_route" and site in row["picks"] and
               [w["waypoint"] for w in row["waypoint_passes"]] == list(range(1,24)) for row in read(snapshot).get("passes", ())):
        return None
    x,y,_,*q = original["actual_base_in_world"]
    roll,pitch,yaw = Rotation.from_quat(q).as_euler("xyz")
    if max(abs(roll),abs(pitch)) > .15:
        return None
    return [x,y,float(yaw)]


def offset(park, delta):
    x,y,yaw = park
    dx,dy,dtheta = delta
    c,s = math.cos(yaw),math.sin(yaw)
    return [x+c*dx-s*dy,y+s*dx+c*dy,math.remainder(yaw+dtheta, math.tau)]


def diverse(candidates, count):
    if not candidates:
        return []
    remaining = sorted(candidates,key=lambda r: hashlib.sha256(("349:"+r["site"]).encode()).hexdigest())
    selected = [remaining.pop(0)]

    def features(row):
        x,y,z = row["fruit_xyz"]
        yaw = row["park"][2]
        return np.array([x/22.,y/19.,z/.32,.35*math.cos(yaw),.35*math.sin(yaw)])

    while remaining and len(selected)<count:
        used = {r["tree"] for r in selected}
        pool = [r for r in remaining if r["tree"] not in used]
        if not pool:
            break
        best = max(pool,key=lambda r:min(np.linalg.norm(features(r)-features(s)) for s in selected))
        remaining.remove(best)
        selected.append(best)
    return selected


def freeze(ledger_path, inventory_path, bench, seed, held, count, out):
    ledger, inventory, bench_data = map(read,(ledger_path,inventory_path,bench))
    indices = {r["site"]:r for r in inventory["rows"]}
    observed = physical.witnessed_reference(seed,bench)
    model_scene = observed["source"]
    excluded = set(held) | {47,114}
    if indices[observed["site"]]["tree"] in excluded:
        raise ValueError("Reserve blind and physically held-out trees; choose a training seed")
    forest = read(observed["wood"])
    register = read(Path(read(seed.parents[2]/"capture_protocol.json")["plan"]))
    grid = Grid.read(Path(register["full_map"]))
    low = replace(grid,pixels=grid.collision_projection(forest["vertices_in_world"],forest["triangles"],WOOD_BAND)[0])
    nav = model_scene/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])

    def clear(pose):
        return grid.covers_footprint(pose,footprint) and low.covers_footprint(pose,footprint)

    candidates = []
    for site,row in ledger["sites"].items():
        if not site.startswith("background_") or site not in indices or row["tree"] in excluded or site == observed["site"]:
            continue
        original = indices[site]
        if not .47 <= original["socket_pose"][2] <= .92:
            continue
        for route in reversed(row["full_route"]):
            reference = Path(route["run"])/"episodes"/site/"accepted.json"
            if not reference.is_file():
                continue
            park = source_pose(reference,site)
            if park is None or not clear(park):
                continue
            candidates.append(dict(site=site,tree=original["tree"],park=park,reference=str(reference),
                                   fruit_xyz=original["socket_pose"][:3],offset=[0.,0.,0.]))
            break
    variants = [dict(site=observed["site"],tree=indices[observed["site"]]["tree"],park=offset(observed["park"],delta),
                     reference=str(seed),fruit_xyz=indices[observed["site"]]["socket_pose"][:3],offset=list(delta))
                for delta in TRAIN_PARK_VARIANTS if clear(offset(observed["park"],delta))]
    sites = diverse(candidates,count)
    if len(sites) < min(count,8) or not variants:
        raise ValueError("No varied physical stop population passed the original footprint checks")
    tasks = [item | dict(key=f"{i:03d}_{item['site']}") for i,item in enumerate([*variants,*sites],1)]
    pins = bench_data["inputs"] | fingerprints([ledger_path,inventory_path,bench,seed,observed["wood"],nav,
        grid.path,grid.image_path,Path(__file__),Path(orbit.__file__),*(Path(item["reference"]) for item in tasks)])
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(schema=SCHEMA,inputs=pins,tasks=tasks,source=str(model_scene),bench=str(bench),
        excluded=sorted(excluded),scope="The parked pose comes from the original orchard; no navigation is run per example."))
    print(json.dumps(dict(physical_stow_candidates=len(tasks),original_sites=len({r['site'] for r in tasks}),
                          distinct_trees=len({r['tree'] for r in tasks}),feasible_reference_artifacts=len(candidates))),flush=True)


def verify_pick(folder, trial):
    site, report_file = trial["site"], folder/"physical_pick.json"
    report, sealed = read(report_file), read(folder/"physical_carry_verified.json")
    require_hashes(report["inputs"] | report["evidence"] | sealed["inputs"])
    if report["site"]!=site or sealed["site"]!=site or len(report["tray_positions"]) != 5:
        raise ValueError("No complete physical deposit was witnessed for the intended apple")
    headers.verify_source_holds(folder,[site])
    events = read(folder/"harvest.json")["events"]
    times = [next(r["sim_time"] for r in events if r["event"]==event) for event in NATIVE_STAGES]
    if not (times[0] < report["break_event"]["sim_s"] < times[1] <= report["opening"]["sim_s"] < times[2] < times[3]):
        raise ValueError("Wrong physical event order for a stow-to-tray example")
    dense = folder/"continuous"/site
    meta = read(dense/"recording.json")
    if meta["terminal_hold_observed"] is not True or Path(meta["source"]) != folder:
        raise ValueError("Missing actual terminal hold after bringing the fruit to the tray")
    with (dense/"samples.jsonl").open() as stream:
        samples = [json.loads(line) for line in stream]
    initial, final = np.asarray(samples[0]["measured_joints"]),np.asarray(samples[-1]["measured_joints"])
    if (np.max(np.abs(initial[:6]-STOW[:6])) > .024 or np.max(np.abs(initial[6:]-STOW[6:])) > .0008 or
        np.max(np.abs(final[:6]-STOW[:6])) > .045):
        raise ValueError("A successful episode must begin and finish at the measured stow posture")
    windows, stats = read_windows(dense,HORIZON)
    if not windows or not (windows[0].stamp_ns/1e9 < times[0] and
        (windows[-1].stamp_ns+HORIZON*PERIOD_NS)/1e9 > times[2]):
        raise ValueError("Continuous measurements did not bracket the entire physical pick")
    brk = report["break_event"]
    signed = fingerprints([report_file,folder/"physical_carry_verified.json",dense/"recording.json",dense/"samples.jsonl",
                           *(p for w in windows for p in w.tracks)]) | report["evidence"] | sealed["inputs"]
    return dict(episode=str(dense),windows=len(windows),stats=stats,signed=signed,break_sim_s=brk["sim_s"],
                measured_initial_arm=initial.tolist(),measured_final_arm=final.tolist(),tray_witnesses=report["tray_positions"])


def worker(root, key):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("96","1"):
        raise RuntimeError("Independent demonstration collection never starts hardware or networked ROS")
    spec = read(root/"protocol.json")
    require_hashes(spec["inputs"])
    if spec["schema"]!=SCHEMA:
        raise ValueError("Wrong collection protocol")
    trial, = [r for r in spec["tasks"] if r["key"]==key]
    reference, bench = Path(trial["reference"]),Path(spec["bench"])
    out = root/"trials"/key
    old = physical.witnessed_reference

    def parked(ref, assay):
        pose = old(ref,assay)
        if pose["site"]!=trial["site"] or str(pose["source"])!=spec["source"] or trial["tree"] in spec["excluded"]:
            raise ValueError("Generated stationary trial changed fruit, source map or held-out assignment")
        if not np.allclose(offset(pose["park"],trial["offset"]),trial["park"],rtol=0.,atol=1.e-6):
            raise ValueError("Only the independently registered, collision-screened parking pose may be spawned")
        return pose | dict(park=trial["park"],inputs=pose["inputs"] | fingerprints([root/"protocol.json"]))

    with patch.object(physical,"witnessed_reference",parked):
        orbit.run(reference,bench,out)
    receipt = verify_pick(out,trial)
    save(out/"verified_stow_to_tray.json",trial | receipt | dict(schema=SCHEMA,complete_route=False))
    print(json.dumps(dict(verified=trial["key"],windows=receipt["windows"])),flush=True)


def campaign(root):
    protocol = read(root/"protocol.json")
    require_hashes(protocol["inputs"])
    (root/"trials").mkdir(exist_ok=True)
    (root/"results").mkdir(exist_ok=True)
    for trial in protocol["tasks"]:
        key = trial["key"]
        if (root/"results"/f"{key}.json").is_file():
            continue
        if (root/"trials"/key).exists():
            raise RuntimeError("An interrupted attempt must retain its original raw files; use a new campaign for retries")
        if shutil.disk_usage(root).free < 10*1024**3:
            raise RuntimeError("Stop before exhausting the recording disk")
        log = root/"results"/f"{key}.log"
        with log.open("x") as stream:
            run = subprocess.run([sys.executable,"-u","-m",__spec__.name,"worker","--root",str(root),"--key",key],
                stdout=stream,stderr=subprocess.STDOUT,check=False)
        verified = root/"trials"/key/"verified_stow_to_tray.json"
        if run.returncode==0 and not verified.is_file():
            raise RuntimeError("A successful return does not count without original data verification")
        save(root/"results"/f"{key}.json",dict(case=trial,exit=run.returncode,verified=str(verified) if verified.is_file() else None))
        print(json.dumps(dict(site=trial["site"], key=key, physically_verified=verified.is_file(),returncode=run.returncode)),flush=True)
    results = [read(root/"results"/f"{trial['key']}.json") for trial in protocol["tasks"]]
    clean = [read(Path(r["verified"])) for r in results if r["verified"]]
    save(root/"summary.json",dict(schema=SCHEMA,successes=len(clean),failures=len(results)-len(clean),
        fruit_counts=dict(Counter(r["site"] for r in clean)), trees=sorted({r["tree"] for r in clean}),
        windows=sum(r["windows"] for r in clean), verified=[r["verified"] for r in results if r["verified"]],
        scope="Successful independent arm demonstrations; not autonomous VLA picks or driving trials."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","run","worker"))
    path = lambda v: Path(v).resolve()
    for name in ("root","ledger","inventory","bench","seed"):
        p.add_argument("--"+name,type=path,required=name=="root")
    p.add_argument("--held-tree",action="append",type=int,default=[])
    p.add_argument("--count",type=int,choices=range(8,49),default=24,metavar="8..48")
    p.add_argument("--key")
    a = p.parse_args()
    if a.command=="freeze":
        if not all((a.ledger,a.inventory,a.bench,a.seed)):
            p.error("Freeze requires ledger, inventory, bench and a known training seed")
        freeze(a.ledger,a.inventory,a.bench,a.seed,a.held_tree,a.count,a.root)
    elif a.command=="worker":
        worker(a.root,a.key)
    else:
        campaign(a.root)
