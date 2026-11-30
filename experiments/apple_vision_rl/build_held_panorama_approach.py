"""Recover independently witnessed approach/close observations before failed later custody."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import orchard_overview_panorama as optics
from .continuous_chunk import (EXECUTE_STEPS, HORIZON, MAX_CAMERA_AGE_NS, MAX_GAP_M,
                               MAX_STEREO_SKEW_NS, PERIOD_NS)
from .continuous_dataset import images_for,read_windows
from .continuous_joint_observation import index_frames,recorded_state
from .paper.approach_capture import fingerprints,require_hashes
from .paper.full_orchard_retimed_header_capture import verify_source_holds
from .paper.joint_stations import read,save

SCHEMA = "held-measured-panorama-approach-only-v1"


def terminal_hold(events):
    stamps = [float(e["sim_time"]) for e in events if e["event"]=="continuous_bilateral_dwell" and
              e["confirmed_samples"]>=40 and e["duration_s"]>=2.05]
    if len(stamps)!=1:
        raise ValueError("One independently observed bilateral stem hold is required")
    return stamps[0]


def exposure_paths(main, side, tick):
    stamps = side["stamps_ns"]
    if (side["t_ns"] != tick or set(stamps) != {"wrist","wide","left","right"}
            or stamps["wrist"] != main.get("wrist_ns") or stamps["wide"] != main.get("overview_ns")
            or any(type(t) is not int or not 0 <= tick-t <= MAX_CAMERA_AGE_NS for t in stamps.values())
            or max(stamps.values())-min(stamps.values()) > MAX_STEREO_SKEW_NS):
        return None
    if side["frames"] != {k:f"{tick}_{k}.jpg" for k in ("left","right")}:
        raise ValueError("Side images must come from the same synchronized observation")
    return side["frames"]


def build(a):
    m = read(a.data/"manifest.json")
    trained = {r["tree"] for r in m["rows"] if r["split"]=="train"}
    manifest = a.data/"manifest.json"
    clock = [d/"protocol.json" for d in a.wave]
    pins = fingerprints([manifest,*clock,Path(__file__),Path(optics.__file__)])
    captures,measured,targets,descriptors = [],[],[],[]
    enrolled = set()
    for folder in a.wave:
        cfg = read(folder/"protocol.json")
        if cfg["purpose"]!="held_original_evaluation_only":
            raise ValueError("The capture must have been registered for evaluation only")
        for item in cfg["tasks"]:
            site,tree = item["site"],item["tree"]
            if tree in trained or tree not in cfg["evaluated_trees"]:
                raise ValueError("A training tree cannot supply the offline comparator")
            trial = folder/"trials"/item["key"]
            receipt = trial/"arm_clock_grip_probe.json"
            if not receipt.exists() or not read(receipt)["confirmed_hold"]:
                continue
            if tree in enrolled:
                raise ValueError("Report one independent original hold per tree")
            closure = read(receipt)
            require_hashes(closure["inputs"])
            verify_source_holds(trial,[site])
            harvest = trial/"harvest.json"
            events = read(harvest)["events"]
            limit = terminal_hold(events)
            stem_trace = trial/"stem_trace.jsonl"
            real_grip = [json.loads(line) for line in stem_trace.read_text().splitlines()]
            real_grip = [row for row in real_grip if row["event"]=="established_grip" and row["sim_s"]<=limit]
            if len(real_grip)!=1:
                raise ValueError("Missing native Gazebo contact custody evidence")
            raw = trial/"continuous"/site
            samples,sidecar = raw/"samples.jsonl",raw/"side_lenses.jsonl"
            metadata = read(raw/"recording.json")
            if metadata["site"]!=site or Path(metadata["source"])!=trial:
                raise ValueError("Held pictures are not those from this original trial")
            tapes,side = index_frames(samples),index_frames(sidecar)
            winners = {k:[] for k in ("approach","close")}
            for w in read_windows(raw,HORIZON)[0]:
                t = w.stamp_ns
                if (t+HORIZON*PERIOD_NS)/1.e9>=limit or t not in side:
                    continue
                lr = exposure_paths(tapes[t],side[t],t)
                if lr is None:
                    continue
                tcp = w.actions[:EXECUTE_STEPS]
                if w.measured[7]>.72*MAX_GAP_M and np.min(tcp[:,6])<.75*MAX_GAP_M and w.measured[7]-tcp[:,6].min()>.0015:
                    label = "close"
                elif np.linalg.norm(tcp[:,:3].sum(axis=0))>.004 and t/1.e9<real_grip[0]["sim_s"]:
                    label = "approach"
                else:
                    continue
                winners[label].append((w,lr))
            if min(map(len,winners.values()))<3:
                raise ValueError("Require synchronized empirical approach and jaw closure, not later unverified stages")
            for stage,cases in winners.items():
                for k in np.linspace(0,len(cases)-1,min(len(cases),12),dtype=int):
                    w,lr = cases[k]
                    wrist,center = w.tracks
                    paths = (wrist,center,raw/lr["left"],raw/lr["right"])
                    for path in paths:
                        with Image.open(path) as original:
                            if original.size != (640,480):
                                raise ValueError("The archived original lens resolution changed")
                    wrist_rgb,*overviews = images_for(replace(w,tracks=paths))
                    panorama = optics.project(dict(zip(("center","left","right"),overviews,strict=True)))
                    captures.append(np.stack([wrist_rgb,panorama]))
                    measured.append(recorded_state(w))
                    targets.append(w.actions)
                    descriptors.append(dict(site=site,tree=tree,stage=stage,time_ns=w.stamp_ns))
                    pins |= fingerprints(paths)
            pins |= closure["inputs"]|fingerprints([receipt,harvest,stem_trace,samples,sidecar,raw/"recording.json"])
            enrolled.add(tree)
    if len(enrolled)<3:
        raise ValueError("Three wholly independent original trees are required")
    require_hashes(pins)
    a.out.mkdir(parents=True,exist_ok=False)
    binary = a.out/"observed_prefixes.npz"
    np.savez_compressed(binary,views=np.asarray(captures,dtype=np.uint8),state=np.asarray(measured),actions=np.asarray(targets))
    save(a.out/"dataset.json",dict(schema=SCHEMA,rows=descriptors,trees=sorted(enrolled),inputs=pins|fingerprints([binary]),
         scope="Only movement before proven opposed stem hold. No claim of detached fruit, carry, release, or VLA success."))
    print(json.dumps(dict(windows=len(captures),sites=sorted({d["site"] for d in descriptors}))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--wave",action="append",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--out",type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
