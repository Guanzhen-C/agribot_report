"""Export real open-jaw advances between a witnessed large turn and the grasp."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import build_native_stem_progress as native
from .build_native_pinch_axis_curriculum import axes
from .continuous_chunk import relative_actions
from .export_physical_pinch_corrections import no_early_contact


SCHEMA = "original-post-turn-open-approach-native7-v1"
PHYSICAL = "verified-original-near-orthogonal-open-pinch-recovery-v1"


def verified_prefix(a, plant, proof, allowed, reserved, pins):
    d = native.read(proof)
    source, tape = proof.parent, Path(d["episode"])
    mark = d["large_open_pinch"]
    path = {name:source/(name+".json") for name in ("visited_stage","joint_pose_correction","physical_pick")}
    names = tape/"samples.jsonl",tape/"side_lenses.jsonl"
    signed = d["signed"]
    if (d["schema"]!="original-physical-open-pinch-pose-correction-v1" or mark["schema"]!=PHYSICAL or
            d["complete_route"] or len(d["tray_witnesses"])!=5 or not 60.<=mark["initial_axis_deg"]<=90. or
            not 0.<=mark["recovered_axis_deg"]<=25. or mark["initial_axis_deg"]-mark["recovered_axis_deg"]<35. or
            d["tree"] in reserved or (d["tree"],d["site"]) not in allowed or
            native.sha256(source/"scene/vehicle.urdf")!=pins[str(a.urdf)] or
            any(str(p) not in signed for p in (*names,*path.values()))):
        raise ValueError("A physical original-tree correction, unchanged arm, and complete custody are required")
    if any(pins[k]!=signed[k] for k in pins.keys()&signed.keys()):
        raise ValueError("Post-turn evidence conflicts with other signed source artifacts")
    stage, corrected, pick = (native.read(p) for p in path.values())
    grip = round(pick["grip"]["sim_s"]*1.e9)
    turn = mark["recovered_ns"]
    if (not mark["ready_ns"]==stage["ready_ns"]<turn==corrected["stamp_ns"]<grip<round(pick["break_event"]["sim_s"]*1.e9) or
            pick["site"]!=d["site"] or pick["grip"]["fruit"]!=pick["break_event"]["fruit"] or
            not (pick["break_event"]["left"] and pick["break_event"]["right"])):
        raise ValueError("The open correction must precede real bilateral same-fruit detachment")
    contact = source/"native_gripper_contact.jsonl"
    no_early_contact(contact,turn)
    pins |= signed | native.fingerprints([proof,contact])
    samples, side = map(native.index_frames,names)
    measured_contact = native.contact_pose(grip,samples)
    stem, orientation = np.asarray(measured_contact[:3]),Rotation.from_quat(measured_contact[3:7])
    ppx = native.raster(stem-np.asarray(native.optics.MOUNT[:3]))
    for w in native.read_windows(tape,native.HORIZON)[0]:
        t = w.stamp_ns
        u = t+native.EXECUTE_STEPS*native.PERIOD_NS
        if not turn<=t<u<grip or t not in side:
            continue
        state, end = native.recorded_state(w), samples[u]
        finish = np.asarray(end["measured"])
        progress = native.advance(state,finish,stem)
        if progress is None or not native.age_allowed(end,"feedback_ns",native.MAX_JOINT_AGE_NS):
            continue
        if max(axes(Rotation.from_quat(r[3:7]),orientation)[0] for r in (state,finish))>28.:
            continue
        pair = native.joined(samples[t],side[t],t)
        if pair is None:
            continue
        future = [samples[t+i*native.PERIOD_NS] for i in range(1,native.HORIZON+1)]
        command = np.asarray([r["command_joints"] for r in future])
        tcp = np.asarray([r["target"] for r in future])
        if (not native.valid_fk(plant.arm,state[8:],state[:8]) or
                not native.valid_fk(plant.arm,end["measured_joints"][:6],finish) or
                not np.allclose(relative_actions(state[:8],tcp),w.actions,atol=1.e-7,rtol=0.) or
                any(not native.age_allowed(f,"command_ns",native.MAX_CMD_AGE_NS) for f in future) or
                any(not native.valid_fk(plant.arm,q[:6],r) or abs(q[6:].sum()-r[7])>1.e-7 for q,r in zip(command,tcp,strict=True))):
            raise ValueError("The synchronized measured and motor poses must describe the exact same trajectory")
        gap = command[:,6:].sum(1)
        if (gap[:native.EXECUTE_STEPS].min()<.82*native.MAX_GAP_M or np.max(abs(command[:,6]-command[:,7]))>.0005 or
                np.max(abs(command[native.EXECUTE_STEPS-1,:6]-np.asarray(end["measured_joints"][:6])))>.05):
            continue
        command[:,6:] = .5*gap[:,None]
        try:
            action = plant.encode(state[8:],command)
        except ValueError:
            continue
        wrist,front = w.tracks
        lenses = dict(center=front,left=tape/pair["left"],right=tape/pair["right"])
        if any(str(p) not in signed for p in (wrist,*lenses.values())):
            raise ValueError("Only the actually recorded original cameras may supervise motion")
        wrist_rgb = native.packed_rgb(wrist)
        panorama = native.optics.project({k:native.packed_rgb(v) for k,v in lenses.items()})
        wp = native.wrist_pixel(state[:8],stem)
        support = (native.supported(panorama,ppx),wp is not None and native.supported(wrist_rgb,wp))
        if any(support):
            band,before,after = progress
            yield (dict(tree=d["tree"],site=d["site"],proof=str(proof),time_ns=t,end_ns=u,band=band,
                        distance_before_m=before,distance_after_m=after,panorama_support=bool(support[0]),
                        wrist_support=bool(support[1])),np.stack([wrist_rgb,panorama]),state,action,finish[:3])


def run(a):
    manifest = native.read(a.manifest)
    if (manifest["overview_panorama"]!=native.optics.document() or len(set(a.proof))!=len(a.proof)):
        raise ValueError("Use the original three-lens panorama and unique physical episodes")
    train = {(r["tree"],r["site"]) for r in manifest["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    pins = native.fingerprints([a.manifest,a.urdf,Path(__file__),Path(native.__file__)])
    plant = native.NativeChunk(a.urdf)
    results = [row for p in a.proof for row in verified_prefix(a,plant,p,train,held,pins)]
    counts = Counter(row[0]["tree"] for row in results)
    if len(counts)<2 or min(counts.values())<2:
        raise ValueError(f"Insufficient original verified post-turn motion; observed {dict(counts)}")
    native.require_hashes(pins)
    rows,x,s,y,end = zip(*results,strict=True)
    a.output.mkdir(parents=True,exist_ok=False)
    arrays = a.output/"post_turn_open_advance.npz"
    np.savez_compressed(arrays,images=x,state=s,actions=y,measured_endpoint_m=end)
    native.save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,counts=counts,arrays=str(arrays),
        inputs=pins|native.fingerprints([arrays]),scope="Real open-jaw movement after large turn, before actual grip. Geometry is used only for offline admission."))
    print(json.dumps(dict(counts=counts,windows=len(rows))),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","urdf","proof","output"):
        parser.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True,action="append" if k=="proof" else "store")
    run(parser.parse_args())
