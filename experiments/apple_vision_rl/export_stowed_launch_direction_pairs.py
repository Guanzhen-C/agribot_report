"""Pair original physical launches with closely matched joints and different visual cues."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_native_shift_action_pairs import exposure,physical
from .build_orchard_panorama import joined,packed_rgb
from .build_panorama_visible_contacts import raster,supported
from .continuous_chunk import EXECUTE_STEPS,HORIZON,MAX_CMD_AGE_NS,PERIOD_NS,relative_actions
from .continuous_dataset import age_allowed,read_windows
from .continuous_joint_observation import index_frames,recorded_state
from .extend_measured_wrist_acquisition import merge_pins
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .parked_scene import STOW


SCHEMA = "measured-stowed-direction-with-different-views-v1"


def supplemental(plant, receipt, pins):
    for r in receipt["results"]:
        tape = Path(r["source"])
        sample_file,side_file = tape/"samples.jsonl",tape/"side_lenses.jsonl"
        if any(str(p) not in pins for p in (sample_file,side_file)):
            raise ValueError("The auxiliary original tape must already be individually signed")
        samples,side = map(index_frames,(sample_file,side_file))
        original = {w.stamp_ns:w for w in read_windows(tape,HORIZON)[0]}
        for row in r["synchronized_supported_launch"]:
            t,u = row["stamp_ns"],row["after_ns"]
            if (u!=t+EXECUTE_STEPS*PERIOD_NS or
                    (r.get("complete_custody") is False and t+HORIZON*PERIOD_NS>=r["first_contact_ns"])):
                raise ValueError("No part of the failed segment may enter model supervision")
            if t not in original:
                continue
            w = original[t]
            state = recorded_state(w)
            after = np.asarray(samples[u]["measured"])
            delta = after[:3]-state[:3]
            if delta[1]>=-.002 or np.linalg.norm(delta)<.003 or np.max(abs(state[8:]-STOW[:6]))>=.15:
                continue
            controls = [samples[t+i*PERIOD_NS] for i in range(1,HORIZON+1)]
            q = np.asarray([v["command_joints"] for v in controls])
            goal = np.asarray([v["target"] for v in controls])
            gap = q[:,6:].sum(1)
            if (any(not age_allowed(v,"command_ns",MAX_CMD_AGE_NS) for v in controls) or
                    not np.allclose(relative_actions(state[:8],goal),w.actions,rtol=0.,atol=1.e-7) or
                    not valid_fk(plant.arm,state[8:],state[:8]) or
                    any(not valid_fk(plant.arm,a[:6],b) or abs(g-b[7])>1.e-7 for a,b,g in zip(q,goal,gap,strict=True))):
                raise ValueError("Every auxiliary sequence must match the observed six joints and total jaw command")
            if gap[:EXECUTE_STEPS].min()<.015 or np.max(abs(q[:,6]-q[:,7]))>.0005:
                continue
            part = joined(samples[t],side[t],t)
            if part is None:
                continue
            wrist,center = w.tracks
            lens = dict(center=center,left=tape/part["left"],right=tape/part["right"])
            if any(str(p) not in pins for p in (wrist,*lens.values())):
                raise ValueError("The body and side exposures must match the witnessed motor sequence")
            q[:,6:] = .5*gap[:,None]
            try:
                motor = plant.encode(state[8:],q)
            except ValueError:
                continue
            visible = optics.project({k:packed_rgb(p) for k,p in lens.items()})
            if supported(visible,r["projected_uv"]):
                yield (dict(site=r["site"],tree=r["tree"],tape=str(tape),stamp_ns=t,uv=r["projected_uv"],
                            auxiliary_partial=r.get("complete_custody") is False),
                       np.stack([packed_rgb(wrist),visible]),state,motor,delta)


def run(a):
    manifest = a.data/"manifest.json"
    doc, labels, sources, complete, partial = map(read,(manifest,a.labels,a.admission,a.complete,a.partial))
    if (doc["overview_panorama"]!=optics.document() or labels["source_manifest"]!=str(manifest) or
            partial["schema"]!="stowed-camera-verified-precontact-launch-only-v1"):
        raise ValueError("Launch examples must be registered to the original camera and motor layout")
    pins = fingerprints([manifest,a.labels,a.admission,a.complete,a.partial,a.urdf,Path(__file__)])
    for d in (labels,sources,complete,partial):
        merge_pins(pins,d["inputs"])
    blocked = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    allowed = {(r["site"],r["tree"]) for r in doc["rows"] if r["split"]=="train" and r["tree"] not in blocked}
    if any((r["site"],r["tree"]) not in allowed for d in (complete,partial) for r in d["results"]):
        raise ValueError("The auxiliary course must not read any held target")
    plant = NativeChunk(a.urdf)
    portable = {r["recording"]:r for r in sources["recordings"] if r.get("physical_scope","complete")=="complete"}
    cache,pool = {},[]
    with (np.load(a.data/"actions.npz",allow_pickle=False) as original,
          np.load(labels["arrays"],allow_pickle=False) as native,(a.data/"camera_jpeg.bin").open("rb") as archive):
        s,offsets,y,ok = original["state"],original["offsets"],native["labels"],native["eligible"]
        for i,r in enumerate(doc["rows"]):
            tape = r["tape"]
            if (not ok[i] or (r["site"],r["tree"]) not in allowed or r["split"]!="train" or
                    r["scope"]!=optics.SCOPE or r["stage"]!="launch" or tape not in portable or
                    s[i,7]<.015 or np.max(abs(s[i,8:]-STOW[:6]))>=.15):
                continue
            if tape not in cache:
                _teacher,_pick,point,_base,evidence = physical(portable[tape])
                cache[tape] = point
                merge_pins(pins,evidence)
            point = cache[tape]
            uv = raster(point-np.asarray(optics.MOUNT[:3]))
            img = exposure(archive,offsets[i])
            if not supported(img[1],uv):
                continue
            _,q,_aux = plant.decode(s[i],y[i])
            p,_r = plant.arm.pose(s[i,8:])
            future,_r = plant.arm.pose(q[EXECUTE_STEPS-1])
            delta = future-p
            if (np.linalg.norm(delta)>=.003 and np.linalg.norm(p-point)-np.linalg.norm(future-point)>=.0015 and
                    (1.+y[i,:EXECUTE_STEPS,6]).min()>=1.65):
                pool.append((dict(site=r["site"],tree=r["tree"],tape=tape,stamp_ns=r["time_ns"],uv=uv,
                                  auxiliary_partial=False),img,s[i],y[i],delta))
    pool.extend(supplemental(plant,complete,pins))
    pool.extend(supplemental(plant,partial,pins))
    pairings = []
    for i,(a0,_img,s0,_cmd,d0) in enumerate(pool):
        if d0[1]>=-.002:
            continue
        for j,(a1,_img,s1,_cmd,d1) in enumerate(pool):
            if (d1[1]<=.002 or a0["tree"]==a1["tree"] or np.max(abs(s0[8:]-s1[8:]))>.10 or abs(s0[7]-s1[7])>.0015 or
                    np.linalg.norm(d0-d1)<.012 or d0@d1>=.60*np.linalg.norm(d0)*np.linalg.norm(d1) or
                    np.linalg.norm(np.asarray(a0["uv"])-a1["uv"])<10.):
                continue
            pairings.append([i,j])
    right = Counter(pool[i][0]["tree"] for i,_ in pairings)
    left = Counter(pool[j][0]["tree"] for _,j in pairings)
    print(json.dumps(dict(windows=len(pool),paired=len(pairings),right=right,left=left)),flush=True)
    if min(len(right),len(left))<3 or len(pairings)<16:
        raise ValueError("Require contrasting launch directions across at least three trees on each side")
    require_hashes(pins)
    rows,x,s,y,delta = zip(*pool,strict=True)
    a.output.mkdir(parents=True,exist_ok=False)
    arrays = a.output/"launch_direction_pairs.npz"
    np.savez_compressed(arrays,images=x,state=s,actions=y,physical_delta_m=delta,pairs=pairings)
    save(a.output/"dataset.json",dict(schema=SCHEMA,arrays=str(arrays),rows=rows,inputs=pins|fingerprints([arrays]),
        scope="Matched actual four-camera departures. Partial examples only precede contact; no fruit location becomes model input."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","admission","complete","partial","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
