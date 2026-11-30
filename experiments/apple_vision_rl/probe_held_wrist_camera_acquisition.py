"""Score unchanged VLA proposals against real held orchard camera geometry, offline."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import probe_held_sampled_pinch_progress as stock
from .continuous_chunk import EXECUTE_STEPS, MAX_GAP_M, integrate
from .paper.approach_capture import fingerprints, require_hashes
from .paper.audit_measured_orchard_camera_occlusion import asset, mesh, rays, verify_cameras
from .paper.audit_orchard_closure_alternatives import stems
from .paper.joint_stations import read
from .parked_scene import CAMERA, TCP, WRIST_FOV, wrist_orientation_in_shell


def enroll(camera,aperture):
    if camera["site"]!=aperture["site"]:
        raise ValueError("The two historical audits must cover the same held fruit")
    spans = {k:[] for k in ("off_camera_open","in_camera_open","empty_pinch")}
    for row,jaw in zip(camera["records"],aperture["frames"],strict=True):
        if row["frame"]!=jaw["frame"]:
            raise ValueError("Each raw image must match its own measured joint and aperture record")
        views = row["views"]
        wrist = views["wrist"]["stem"]["opaque_canopy_clear"]>=3
        chassis = any(views[k]["stem"]["opaque_canopy_clear"]>=3 for k in ("center","left","right"))
        if not chassis or jaw["nearest_distance_mm"]<=65.:
            continue
        if row["state"]=="closed_empty" and not wrist and jaw["aperture_mm"]<=8.:
            stage = "empty_pinch"
        elif row["state"]=="before_first_empty_close" and jaw["aperture_mm"]>=14.:
            stage = "in_camera_open" if wrist else "off_camera_open"
        else:
            continue
        spans[stage].append(int(Path(row["frame"]).stem.removeprefix("chunk_")))
    if min(map(len,spans.values()))<2:
        raise ValueError("Require real recorded open, wrist-view loss and empty pinch contexts")
    return {idx:k for k,seq in spans.items() for idx in
            (seq[i] for i in np.linspace(0,len(seq)-1,num=min(len(seq),4),dtype=int))}


def wrist(pose,base,center,stem,wood,canopy):
    world = Rotation.from_quat(base[3:])
    roll = world*Rotation.from_quat(pose[3:7])
    eye = base[:3]+world.apply(pose[:3])+roll.apply(CAMERA-TCP)
    optical = roll*wrist_orientation_in_shell()
    v = optical.inv().apply(center-eye)
    distance = float(np.linalg.norm(v))
    if distance<=1.e-6:
        raise ValueError("A valid camera cannot coincide with the held stem")
    off = float(np.rad2deg(np.arctan2(np.linalg.norm(v[1:]),v[0])))
    return dict(angle_deg=off,cam_distance_mm=distance*1000.,gap_mm=float(pose[7]*1000.),
                **rays(eye,optical,stem,WRIST_FOV,wood,canopy))


def summarized(rows,stages):
    results = {}
    for key in sorted(set(stages.values())):
        hits = [r for r in rows if stages[r["batch"]]==key]
        final = [r["proposed_prefix"][-1] for r in hits]
        gain = [r["start"]["angle_deg"]-end["angle_deg"] for r,end in zip(hits,final,strict=True)]
        open_prefix = [min(p["gap_mm"] for p in r["proposed_prefix"])>=.82*MAX_GAP_M*1000. for r in hits]
        clear = [p["opaque_canopy_clear"]>=3 for p in final]
        results[key] = dict(samples=len(hits),median_front_axis_gain_deg=float(np.median(gain)),
                            endpoint_stem_in_view=sum(p["in_view"]>=3 for p in final),
                            endpoint_stem_clear=sum(clear),stayed_open=sum(open_prefix),
                            endpoint_stem_clear_and_stayed_open=sum(c and o for c,o in zip(clear,open_prefix,strict=True)),
                            reopened_4_mm=sum(end["gap_mm"]-r["start"]["gap_mm"]>=4. for r,end in zip(hits,final,strict=True)))
    return results


def verified_snapshot(inputs,original,snapshot):
    key = str(original)
    digest = inputs.get(key)
    if digest is None or fingerprints([original]).get(key)==digest:
        return inputs,False
    retired = fingerprints([snapshot])
    if original.suffix!=".py" or len(retired)!=1 or next(iter(retired.values()))!=digest:
        raise ValueError("An old trainer snapshot must match the exact signed source bytes")
    return {k:v for k,v in inputs.items() if k!=key}|retired,True


def run(a):
    camera,aperture = read(a.visibility),read(a.aperture)
    stage = enroll(camera,aperture)
    scene = a.route/"scene/world.sdf"
    terminal = a.route/"episodes"/camera["site"]/"route_stop_result.json"
    stopped = read(terminal)
    if stopped["model"]!=aperture["model"] or stopped["tray"]:
        raise ValueError("Use the original test-only footage with unmoved fruit")
    aud = camera["inputs"]
    extra = fingerprints([a.visibility,a.aperture,a.wood,a.canopy,scene,terminal,Path(__file__)])
    if any(aud.get(str(p))!=extra[str(p)] for p in (a.wood,a.canopy,scene,terminal)):
        raise ValueError("The original camera and obstacle geometry no longer match the archive")
    if any(aud[k]!=aperture["inputs"][k] for k in aud.keys() & aperture["inputs"].keys()):
        raise ValueError("The two original held audits disagree on provenance")
    pins = aud | aperture["inputs"] | extra
    require_hashes(pins)
    tree = ET.parse(scene).getroot().find("world")
    verify_cameras(tree)
    orchard = tree.find("model[@name='orchard_geometry']")
    wood,canopy = (mesh(p,asset(orchard,name)) for p,name in ((a.wood,"trunks"),(a.canopy,"leaves")))
    center,axis,half,kind = stems(scene)[stopped["model"]]
    if kind!="physical":
        raise ValueError("Reject decorative stems as physical validation")
    geometry = center+np.linspace(-.92*half,.92*half,17)[:,None]*axis
    base = np.asarray(stopped["parked_base_in_world"])
    save,load = stock.save,stock.read
    snapshot_paths = dict(a.source_snapshot)
    allowed_root = Path(__file__).resolve().parent
    if any(not p.is_relative_to(allowed_root) or p.suffix!=".py" for p in snapshot_paths):
        raise ValueError("Only a retired local trainer source may use a verified snapshot")
    substitution = {}

    def reviewed(path):
        doc = load(path)
        if path not in (a.before.parent/"protocol.json",a.after.parent/"protocol.json"):
            return doc
        sources = doc["inputs"]
        for old,new in snapshot_paths.items():
            sources,used = verified_snapshot(sources,old,new)
            if used:
                substitution.setdefault(str(path),{})[str(old)] = str(new)
        return doc|dict(inputs=sources)

    @torch.inference_mode()
    def proposed(actor,images,states,_target,_axis):
        rows = []
        for seed in stock.SEEDS:
            outputs = actor.predict_native(images,states,[stock.PROMPT]*len(states),
                                           generator=torch.Generator().manual_seed(seed))
            for index,state,(actions,path,_) in zip(stock.BATCHES,states,outputs,strict=True):
                stock.check_certificate(actor.native,state,actions,path)
                start = wrist(state[:8],base,center,geometry,wood,canopy)
                prefix = [wrist(p,base,center,geometry,wood,canopy)
                          for p in integrate(state[:8],actions)[:EXECUTE_STEPS]]
                rows.append(dict(batch=index,seed=seed,start=start,proposed_prefix=prefix))
        return dict(counts=summarized(rows,stage),samples=rows)

    def signed(path,doc):
        if any(doc["inputs"][k]!=pins[k] for k in doc["inputs"].keys() & pins.keys()):
            raise ValueError("Historical and reconstructed archives disagree")
        doc |= dict(observed_context=stage,inputs=doc["inputs"]|pins,historical_source_snapshots=substitution,
                    scope="Actual archived input; model proposals only. Finite stem visibility is ray geometry, not image identity, "
                          "self-occlusion, safe actuation, or physical harvest. Target never reaches policy inputs.")
        require_hashes(doc["inputs"])
        return save(path,doc)

    with (patch.object(stock,"BATCHES",tuple(sorted(stage))),patch.object(stock,"sample",proposed),
          patch.object(stock,"save",signed),patch.object(stock,"read",reviewed)):
        stock.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("alignment","route","training","urdf","before","after","visibility","aperture","wood","canopy","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--source-snapshot",nargs=2,type=lambda s:Path(s).resolve(),action="append",default=[])
    torch.set_num_threads(2)
    run(p.parse_args())
