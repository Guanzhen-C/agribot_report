"""Record real open-jaw stops along partial advances, without deploying any policy."""

import argparse
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from . import native_orchard_phase_capture as capture, native_orchard_phase_challenge as geometry
from . import native_orchard_assay_transfer as drive, native_orchard_transfer as native, native_orchard_views as views
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "native-orchard-measured-partial-advance-v167"
PROFILES = (("p33",.07,0), ("p36",.085,1), ("p38",-.09,0), ("p37",.20,1))
FRACTIONS = (.35,.70)
FRAME_ROLES = ("start","open_35","open_70","terminal")


def freeze(survey, fit, out):
    past, manifest = survey/"verified_view_survey.json",survey/"protocol.json"
    survey_lock, spec = read(past),read(manifest)
    card = fit/"verified_phase_fit.json"
    chosen = read(card)
    require_hashes(survey_lock["inputs"]|chosen["inputs"])
    src = Path(spec["source"])
    _,world = native.source_manifest(src)
    raw = views.fruit_poses(world)
    stock = {r["id"]:r for r in survey_lock["rows"] if r["state"]=="captured"}
    fp = yaml.safe_load(yaml.safe_load((src/"rdk/nav2.yaml").read_text())["local_costmap"]["local_costmap"]
                        ["ros__parameters"]["footprint"])
    grid = Grid.read(src/"rdk/map.yaml")
    jobs = []
    for i,(park_id,dyaw,k) in enumerate(PROFILES):
        row = stock[park_id]
        fitted = row["park"]
        park = [*fitted[:2],fitted[2]+dyaw]
        a,b = capture.FRUITS[k],capture.FRUITS[1-k]
        side = geometry.projected_side(park,raw,a,b) or views.paired_order(row["conditions"][0]["support"],a,b)
        if side is None or not grid.covers_footprint(park,fp):
            raise ValueError("Partial-progress cohort must remain in the original map and use its nominal camera")
        tag = f"partial_{i:02d}_{park_id}_apple{a[-1]}"
        jobs.append(dict(id=tag,split="prospective_partial",case=dict(id=tag,park=park,target=a,context=b,side=side)))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(schema=SCHEMA,source=str(src),jobs=jobs,fit=str(fit),
         inputs=survey_lock["inputs"]|chosen["inputs"]|fingerprints([past,manifest,card,Path(__file__),
                              Path(capture.__file__),Path(geometry.__file__)]),
         scope="Frozen different-heading open-jaw physical observations only. No target-6 frames or "
               "model votes choose the jobs. The intermediate stops are a controlled stress, not their natural rate."))


def certify(samples):
    if [row["role"] for row in samples]!=list(FRAME_ROLES):
        raise ValueError("No incomplete trajectory can supply a measured physical progress label")
    first = samples[0]
    signed = []
    motion_axis = np.asarray(first["axis"])
    for entry in samples:
        if entry["model"]!=first["model"] or entry["base"] is None:
            raise ValueError("A progress observation switched its physical target or lost the pose witness")
        gap = drive.recorded_pose_gap(entry["base"],first["base"])
        displacement = np.subtract(entry["tcp"],first["tcp"])
        along = float(np.dot(displacement,motion_axis))
        orthogonal = float(np.linalg.norm(displacement-along*motion_axis))
        if gap["position_m"]>.005 or gap["angle_rad"]>.015 or orthogonal>.003:
            raise ValueError("Base drift or a non-axial movement broke the registered advance")
        signed.append(along)
    expected = .075*np.asarray([0.,*FRACTIONS,1.])
    if (np.max(np.abs(np.subtract(signed,expected)))>.004 or
            any(any(b[k]<=a[k] for k in ("wrist_ns","overview_ns")) for a,b in zip(samples,samples[1:]))):
        raise ValueError("Open-jaw poses or timestamps do not certify the partial stroke")
    return signed


def sample(source, folder, job):
    from agribot_hil_apple.harvest import pose
    from parked_scene import VIEW_DISTANCE
    from task_vla_rollout import WholePick

    dispatch, observe = WholePick.execute, WholePick.observe
    paths,samples = [],[]

    def snapshot(pick, role):
        # This is the original wrist acquisition and encoder. The teacher still owns the action.
        x,state,wrist,overview,obs,_ = observe(pick,72)
        path = pick.directory/(role+".npz")
        np.savez_compressed(path,views=x,state=state,instruction=pick.instruction)
        paths.append(path)
        samples.append(dict(role=role,path=str(path),model=pick.model,wrist_ns=wrist,overview_ns=overview,
                            base=obs["base_in_world"],tcp=(state[2:5]*.5).tolist(),axis=pick.direction.tolist()))

    def segmented(pick, action):
        if action.name!="ADVANCE":
            return dispatch(pick,action)
        if pick.phase!="pregrasp" or pick.arm.policy is not None:
            raise RuntimeError("Only the open-jaw data collection teacher may segment its stock trajectory")
        snapshot(pick,FRAME_ROLES[0])
        for index,f in enumerate(FRACTIONS,start=1):
            at = pick.target+f*VIEW_DISTANCE*pick.direction
            pick.arm.execute(pick.arm.cartesian(pick.arm.state(),pose(at,pick.q)))
            snapshot(pick,FRAME_ROLES[index])
        result = dispatch(pick,action)
        snapshot(pick,FRAME_ROLES[-1])
        return result

    with patch.object(WholePick,"execute",segmented):
        default = capture.record(source,folder,job)
    error = default["error"]
    signed = None
    if default["status"]=="verified":
        try:
            signed = certify(samples)
        except ValueError as e:
            error = str(e)
    result = dict(job=job,verified=signed is not None,error=error,frames=samples,
                  measured_progress_m=signed,inputs=default["inputs"] | fingerprints([folder/"result.json",*paths]))
    save(folder/"partial_result.json",result)
    print(json.dumps(dict(id=job["id"],qualified=result["verified"],progress= signed,error=error)),flush=True)
    return result


def record(root):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("94","1"):
        raise RuntimeError("Use only the isolated software simulation")
    protocol = root/"protocol.json"
    spec = read(protocol)
    if spec["schema"]!=SCHEMA:
        raise ValueError("Expected original-orchard partial-progress registration")
    require_hashes(spec["inputs"])
    results,lock = [],spec["inputs"]|fingerprints([protocol])
    with simulation_slot():
        for job in spec["jobs"]:
            folder = root/"episodes"/job["id"]
            result = sample(Path(spec["source"]),folder,job)
            lock |= result["inputs"]|fingerprints([folder/"partial_result.json"])
            results.append(result)
    save(root/"verified_partial_progress.json",dict(schema=SCHEMA,inputs=lock,rows=results,
                    registered=len(results),verified=sum(r["verified"] for r in results)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","record"))
    for key in ("root","survey","fit"):
        p.add_argument("--"+key,type=lambda s: Path(s).resolve(),required=key=="root")
    args = p.parse_args()
    freeze(args.survey,args.fit,args.root) if args.mode=="freeze" else record(args.root)
