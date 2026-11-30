"""Qualify the already frozen alternate parks without any learned action scores."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .orchard_native_census import MECHANICS
from .orchard_native_direction_pair import SCHEMA as FRONT, canopy_point
from .orchard_native_prospective import SCHEMA as ADMISSION


SCHEMA = "secondary-orchard-camera-before-arm-v1"
ATTRS = ("tree","split","stratum","previous_wrist_collection")


def freeze(prior,root):
    names = ("census.json","nominations.json","mechanics.json","front/summary.json")
    paths = [prior/name for name in names]
    census,nominations,arms,front = (read(p) for p in paths)
    signed = fingerprints([Path(__file__),*paths])
    for x in (census,nominations,arms,front):
        signed |= x["inputs"]
    require_hashes(signed)
    assert [r["tree"] for r in census["rows"]]==[r["tree"] for r in nominations["rows"]]
    old = {(r["tree"],r["site"]):r for r in front["rows"] if r.get("front_path")}
    preferred = {r["tree"]:r["selected"] for r in arms["records"] if r["selected"]}
    rows = []
    for row in nominations["rows"]:
        candidates = []
        for fruit in row["fruits"]:
            site = fruit["site"]
            for rank,station in enumerate(fruit["stations"]):
                registered = preferred.get(row["tree"])
                same = registered is not None and registered["station"]==station
                candidates.append(dict(site=site,rank=rank,station=station,
                      primary=old.get((row["tree"],site)) if same else None))
        rows.append({k:row[k] for k in ATTRS}|dict(candidates=candidates,default_site=row["fruits"][0]["site"]))
    root.mkdir(exist_ok=False)
    save(root/"fixed_alternatives.json",dict(schema=SCHEMA,inputs=signed,rows=rows,source=str(prior),
         catalogue=census["catalogue"],scope="Secondary admission in the original geometry rank within each tree. "
         "All exact route-certified parks are recorded. No policy trajectory or score used."))
    print(json.dumps(dict(trees=len(rows),alternate_stations=sum(len(r["candidates"]) for r in rows))),flush=True)


def capture(root):
    from rclpy import init, try_shutdown
    from simulate import gazebo

    from .body_capture import observe,render_scene
    from .broad_wrist_cohort import visible_prompt
    from .collect import simulation_slot
    from .survey import Probe

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("This is a passive probe in a private local Gazebo scene")
    fixed = root/"fixed_alternatives.json"
    frozen = read(fixed)
    cat = read(Path(frozen["catalogue"]))
    require_hashes(frozen["inputs"]|cat["fingerprints"])
    items = {s["site"]:s for s in cat["sites"]}
    out = root/"front"
    out.mkdir(exist_ok=False)
    world = out/"world.sdf"
    render_scene(Path(cat["source"]),world,True)
    rows, signed = [], fingerprints([fixed,world,Path(__file__)])
    with simulation_slot():
        init()
        probe = Probe()
        try:
            with gazebo(out,out/"gazebo.log") as (process,_):
                probe.wait_for_simulator()
                for row in frozen["rows"]:
                    captures = []
                    for c in row["candidates"]:
                        tree,site,rank = row["tree"],c["site"],c["rank"]
                        entry = dict(site=site,rank=rank)
                        captures.append(entry)
                        if c["primary"] is not None:
                            entry.update(c["primary"])
                            continue
                        if process.poll() is not None:
                            raise RuntimeError("Gazebo ended before capturing the frozen alternatives")
                        try:
                            obs,note = observe(probe,dict(base=c["station"]["base"]),items[site])
                        except TimeoutError as error:
                            entry.update(status="capture_incomplete",reason=str(error))
                            continue
                        path = out/f"tree_{tree:03d}_{site}_{rank}.npz"
                        np.savez_compressed(path,**obs)
                        signed |= fingerprints([path])
                        base = obs["measured_base"]
                        prompt = visible_prompt(obs["rgb"],obs["depth_m"],obs["camera_in_base"],obs["fov"],
                                                canopy_point(items[site],base))
                        entry.update(status="unpromptable",base=base,front_path=str(path),
                                     front_sha256=file_hash(path),center_probe=note)
                        if prompt is not None:
                            entry.update(status="captured",pixel=prompt[0],cue=prompt[1].tolist())
                    rows.append({k:row[k] for k in ATTRS}|dict(captures=captures))
                    print(json.dumps(dict(tree=row["tree"],status=dict(Counter(c["status"] for c in captures)))),flush=True)
        finally:
            probe.destroy_node()
            try_shutdown()
    save(out/"all_captures.json",dict(schema=SCHEMA,inputs=signed,rows=rows))


def qualify(root):
    from .anchored_reach import planning_session
    from .park_reach_search import Wood
    from .terminal_view_plan import plan_one

    fixed,views=root/"fixed_alternatives.json",root/"front/all_captures.json"
    cfg,images=read(fixed),read(views)
    prior=Path(cfg["source"])
    census=read(prior/"census.json")
    cat=read(Path(cfg["catalogue"]))
    assert len(cfg["rows"])==len(images["rows"])
    require_hashes(cfg["inputs"]|images["inputs"]|cat["fingerprints"])
    woods=Path(cat["wood_cache"])
    forest=Wood(read(woods))
    out=root/"proofs"
    out.mkdir(exist_ok=False)
    signed=fingerprints([Path(__file__),fixed,views,woods])
    records,admissions,front=[],[],[]
    with planning_session(out,cat) as oracle:
        for row,im in zip(cfg["rows"],images["rows"],strict=True):
            common={k:row[k] for k in ATTRS}
            if any(im[k]!=row[k] for k in ATTRS):
                raise ValueError("Frozen tree order changed")
            nominated=None
            good_view=None
            if len(row["candidates"])!=len(im["captures"]):
                raise ValueError("Incomplete per-tree visibility ledger")
            checked=[]
            for c,v in zip(row["candidates"],im["captures"],strict=True):
                site,rank=c["site"],c["rank"]
                if (site,rank)!=(v["site"],v["rank"]):
                    raise ValueError("Frozen station order changed")
                item=dict(site=site,rank=rank,status=v["status"],camera_evidence=v.get("front_path"))
                checked.append(item)
                if v["status"]!="captured":
                    continue
                if nominated is not None:
                    item["status"]="after_first_joint_admission"
                    continue
                path=out/f"tree_{row['tree']:03d}_{site}_{rank}.json"
                test=plan_one(oracle,common|dict(site=site,stations=[c["station"]]),forest,cat["sites"])
                save(path,test)
                signed |= fingerprints([path])
                count=len(test["selected"]["actions"]) if test["selected"] else 0
                item.update(proof=str(path),actions=count,status="admitted" if count>=2 else "arm_veto")
                if count>=2:
                    nominated=test
                    good_view=common|{k:v[k] for k in ("site","status","base","front_path","front_sha256","pixel","cue")}
            admissions.append(common|dict(attempts=checked,selected_site=nominated["site"] if nominated else None))
            fallback=("no_route" if not checked else "no_qualified_alternate_station")
            records.append(nominated or common|dict(site=row["default_site"],stations=[],selected=None))
            front.append(good_view or common|dict(site=row["default_site"],status=fallback))
            print(json.dumps(dict(tree=row["tree"],status=front[-1]["status"])),flush=True)
    verified=signed|cfg["inputs"]|images["inputs"]
    reg,admission,arms,summary=(root/n for n in ("registration.json","admission.json","mechanics.json","front/summary.json"))
    save(root/"census.json",census)
    save(admission,dict(schema=ADMISSION,inputs=verified,rows=admissions,checkpoints=census["checkpoints"],
         outcomes_observed=False,scope="Secondary registered geometry and raw front-camera visibility. "
         "First joint camera and two-direction mechanical pass per tree, no VLA or policy rollout."))
    save(reg,census|dict(inputs=verified|fingerprints([admission]),
         targets=[{k:r[k] for k in (*ATTRS,"site")} for r in records]))
    save(arms,dict(schema=MECHANICS,inputs=verified|fingerprints([reg,admission]),records=records))
    save(summary,dict(schema=FRONT,inputs=verified|fingerprints([reg,admission,arms]),rows=front,
         scope="Actual mounted RGB-D and the first eligible arm-checked alternate parking pose."))
    print(json.dumps(dict(trees=len(records),admissions=sum(r["selected"] is not None for r in records))),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","capture","qualify"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--prior",type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.action=="freeze":
        if not a.prior:
            p.error("Supply the original no-policy census")
        freeze(a.prior,a.root)
    elif a.action=="capture":
        capture(a.root)
    else:
        qualify(a.root)


if __name__=="__main__":
    main()
