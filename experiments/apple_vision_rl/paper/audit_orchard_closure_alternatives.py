"""Identify what actual closed-jaw poses approached in the frozen original orchard."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .audit_held_route_candidate_coverage import CLOSE_M, JAW_M
from .joint_stations import read, save


def transform(node):
    pose = node.find("pose")
    if pose is None:
        return np.zeros(3),Rotation.identity()
    if pose.attrib:
        raise ValueError("The stem comparison must use the recorded default SDF reference frames")
    xyz = np.asarray(pose.text.split(),dtype=float)
    if xyz.shape!=(6,) or not np.isfinite(xyz).all():
        raise ValueError("Invalid original orchard pose")
    return xyz[:3],Rotation.from_euler("xyz",xyz[3:])


def combine(parent,child):
    p,r = parent
    c,a = transform(child)
    return p+r.apply(c),r*a


def stems(path):
    world = ET.parse(path).getroot().find("world")
    result = {}
    for model in world.findall("model"):
        name = model.attrib["name"]
        if name=="orchard_background_apples":
            link = model.find("link[@name='fruit_visuals']")
            selected = [(v.attrib["name"][:-5],v,"visual_only") for v in link.findall("visual")
                        if re.fullmatch(r"background_\d+_stem",v.attrib["name"])]
        elif re.fullmatch(r"harvest_apple_\d+",name):
            link = model.find("link[@name='fruit']")
            selected = [(name,link.find("collision[@name='grasp_stem']"),"physical")]
        else:
            continue
        frame = combine(transform(model),link)
        for k,node,kind in selected:
            centre,rot = combine(frame,node)
            half = .5*float(node.findtext("geometry/cylinder/length"))
            axis = rot.apply([0.,0.,1.])
            if k in result or not math.isfinite(half) or half<=0.:
                raise ValueError("Unexpected duplicate or invalid finite fruit stem")
            result[k] = centre,axis,half,kind
    if len(result)<100:
        raise ValueError("Expected the full original orchard, not a substitute with a single fruit")
    return result


def distance(xyz, centres, axes, half):
    rel = xyz[:,None,:]-centres[None,:,:]
    parallel = (rel*axes[None]).sum(axis=-1)
    return np.linalg.norm(rel-np.clip(parallel,-half,half)[...,None]*axes[None],axis=-1)


def run(a):
    alignment = read(a.alignment)
    site = alignment["site"]
    proof, = (r for r in alignment["comparisons"] if r["run"]==str(a.run))
    folder = a.run/"episodes"/site
    terminal = folder/"route_stop_result.json"
    stopped = read(terminal)
    expected = stopped["model"]
    if (not expected or stopped["site"]!=site or stopped["tray"] or proof["issued"]!=stopped["issued_chunks"]):
        raise ValueError("Use the failed stopped held-orchard trial before other apples have moved")
    scene = a.run/"scene/world.sdf"
    active = stems(scene)
    origin = stems(a.original_world)
    if expected not in active or site not in origin or active[expected][-1]!="physical":
        raise ValueError("The expected original decorative site was not promoted at this stop")
    retained = [n for n in active if active[n][-1]=="visual_only"]
    if any(n not in origin or not np.allclose(active[n][0],origin[n][0],rtol=0.,atol=1.e-8) for n in retained):
        raise ValueError("A decorative orchard competitor moved between the signed original and runtime scene")
    if np.linalg.norm(active[expected][0]-origin[site][0])>.005:
        raise ValueError("The recorded physical stem is not at the intended original fruit")
    trace = a.run/"stem_trace.jsonl"
    all_events = [json.loads(line) for line in trace.read_text().splitlines()]
    if any(r["event"] not in ("criteria","anchored") for r in all_events):
        raise ValueError("Not all dynamic fruit stems can be treated as their anchored scene positions")
    pins = alignment["inputs"]
    require_hashes(pins)
    if str(a.original_world) not in pins:
        raise ValueError("The original orchard layout must already be in the signed route witnesses")
    packets = sorted(folder.glob("chunk_????.npz"))
    if len(packets)!=proof["frames"] or any(str(p) not in pins for p in packets):
        raise ValueError("No uncertified or omitted real actuator observation in the geometric audit")
    rows,stamp = [],[]
    for packet in packets:
        with np.load(packet,allow_pickle=False) as f:
            rows.append(f["measured"])
            stamp.append(int(f["sampled_ns"]))
    rows = np.asarray(rows)
    park = np.asarray(stopped["parked_base_in_world"])
    tcp = park[:3]+Rotation.from_quat(park[3:]).apply(rows[:,:3])
    names = sorted(active)
    centres,axes,half,kinds = zip(*(active[name] for name in names),strict=True)
    d = distance(tcp,np.asarray(centres),np.asarray(axes),np.asarray(half))
    nearest = d.argmin(axis=1)
    result = []
    for i,name in enumerate(packets):
        j = int(nearest[i])
        result.append(dict(frame=name.name,stamp_ns=stamp[i],aperture_mm=1000.*float(rows[i,7]),
            nearest=names[j],kind=kinds[j],nearest_distance_mm=1000.*float(d[i,j]),
            tested_target_distance_mm=1000.*float(d[i,names.index(expected)])))
    closed = np.flatnonzero(rows[:,7]<=JAW_M)
    if not len(closed):
        raise ValueError("This particular audit requires an actual measured low-aperture subset")
    best = min(closed,key=lambda i:d[i,nearest[i]])
    closure_near = [i for i in closed if d[i,nearest[i]]<=CLOSE_M]
    other = np.asarray(names)!=expected
    summary = dict(frames=len(tcp),original_stems=len(names),low_aperture_frames=len(closed),
        low_aperture_within_any_hist_radius=len(closure_near),
        low_aperture_nearest_distribution=dict(Counter(names[nearest[i]] for i in closed)),
        nearest_at_closure=result[best],min_other_stem_all_frames_mm=1000.*float(d[:,other].min()),
        min_target_stem_all_frames_mm=1000.*float(d[:,~other].min()))
    pins = pins|fingerprints([a.alignment,scene,terminal,trace,Path(__file__)])
    require_hashes(pins)
    save(a.output,dict(site=site,model=expected,summary=summary,frames=result,inputs=pins,
        scope="Distances to finite frozen SDF stem axes and real measured TCP, not intent, visual identity, clearance or contact. "
              "Decorative stems are not physical picks. No record or coordinates are given to the learned policy."))
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("alignment","run","original-world","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
