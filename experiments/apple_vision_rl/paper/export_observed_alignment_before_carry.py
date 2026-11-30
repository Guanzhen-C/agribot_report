"""Retain proven approach and closure from a real teacher custody failure."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_dataset import sha256
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "physical-approach-and-closure-without-tray-v1"
REFUSAL = "RuntimeError: No certified native orientation-constrained tray path"


def witnessed(a):
    from . import full_orchard_retimed_header_capture as headers

    trial = a.collection/"trials"/a.key
    registry = a.collection/"protocol.json"
    summary = a.collection/"results"/(a.key+".json")
    log = summary.with_suffix(".log")
    case, = [r for r in read(registry)["tasks"] if r["key"]==a.key]
    failure = read(summary)
    if (failure["returncode"]!=1 or failure["proof"] or REFUSAL not in log.read_text() or
            case["correction_role"]!="realign_near"):
        raise ValueError("Require a physically visited alignment whose later transfer explicitly failed")
    rows = read(a.manifest)["rows"]
    site,tree = case["site"],case["tree"]
    if not any(r["site"]==site and r["tree"]==tree and r["split"]=="train" for r in rows) or any(
            r["tree"]==tree and r["split"]!="train" for r in rows):
        raise ValueError("Held or different orchard fruit cannot provide local alignment supervision")
    source = trial/"visited_stage.json"
    stage = read(source)
    if stage["source"] != case["from_archive"]:
        raise ValueError("This teacher did not start at the latest VLA's actual pose")
    if sha256(trial/"scene/vehicle.urdf") != sha256(a.urdf):
        raise ValueError("The installed source arm changed")
    stem,events = trial/"stem_trace.jsonl",trial/"harvest.json"
    physical = [json.loads(l) for l in stem.read_text().splitlines()]
    hold, = [r for r in physical if r["event"]=="established_grip"]
    detached, = [r for r in physical if r["event"]=="break"]
    if hold["fruit"] != detached["fruit"] or hold["stem_broken"] or not (detached["left"] and detached["right"]):
        raise ValueError("A partial alignment still requires bilateral same-fruit hold and actual detachment")
    steps = read(events)
    if steps["harvested"] or any(e["event"]=="fruit_deposited_in_physics" for e in steps["events"]):
        raise ValueError("Keep this evidence separate from a full custody demonstration")
    headers.verify_source_holds(trial,[site])
    contact, refusal = [[e for e in steps["events"] if e["event"]==k and e["model"]==hold["fruit"]][0]
                       for k in ("stem_contacts_confirmed","native_constrained_loaded_refused")]
    grip_ns, break_ns = (round(x["sim_s"]*1.e9) for x in (hold, detached))
    if not stage["ready_ns"] < round(contact["sim_time"]*1.e9) <= grip_ns < break_ns < round(refusal["sim_time"]*1.e9):
        raise ValueError("Require the actual pre-carry contact order")
    raw = trial/"continuous"/site
    capture = raw/"recording.json"
    record = read(capture)
    if record["source"]!=str(trial) or record["terminal_hold_observed"]:
        raise ValueError("Do not admit a continuation beyond the real partial trial")
    pins = read(registry)["inputs"] | stage["inputs"] | fingerprints([registry,summary,log,source,stem,events,capture,
        trial/"arm_commands.jsonl",trial/"retimed_dwell.jsonl",trial/headers.RAW_NAME,trial/"physical_trial_plan.json",
        raw/"samples.jsonl",raw/"side_lenses.jsonl",
        a.urdf,a.manifest,Path(__file__)])
    require_hashes(pins)
    return case,raw,stage["ready_ns"],grip_ns,break_ns,pins


def certify(a):
    case,tape,start,grip,broken,pins = witnessed(a)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"physical_prefix_receipt.json", dict(schema=SCHEMA, case=case,
        recording=str(tape), verified_window_ns=[start,grip,broken],
        urdf=str(a.urdf), manifest=str(a.manifest), inputs=pins, complete_custody=False))
    print(json.dumps(dict(site=case["site"], start_ns=start, grip_ns=grip,
                          actual_detachment_ns=broken, complete_custody=False)),flush=True)


def run(a):
    from .. import export_physical_pinch_corrections as native

    receipt = read(a.evidence)
    if (receipt["schema"] != SCHEMA or receipt["complete_custody"] is not False or
            receipt["urdf"] != str(a.urdf) or receipt["manifest"] != str(a.manifest)):
        raise ValueError("Original sensor and motion provenance must be verified before learning")
    pins = receipt["inputs"] | fingerprints([a.evidence])
    require_hashes(pins)
    case,tape = receipt["case"],Path(receipt["recording"])
    start,grip,broken = receipt["verified_window_ns"]
    traces = [tape/k for k in ("samples.jsonl","side_lenses.jsonl")]
    frames,side = map(native.index_frames,traces)
    witness = native.contact_pose(grip,frames)
    reference = Rotation.from_quat(witness[3:7])
    plant = native.NativeChunk(a.urdf)
    pictures, states, labels, rows, used = [], [], [], [], []
    omitted = Counter()
    for w in native.read_windows(tape,native.HORIZON)[0]:
        t = w.stamp_ns
        predicted = t+native.EXECUTE_STEPS*native.PERIOD_NS
        if not start <= t < grip or t+native.HORIZON*native.PERIOD_NS >= broken or t not in side:
            continue
        part = native.joined(frames[t],side[t],t)
        if part is None:
            continue
        state = native.recorded_state(w)
        future = [frames[t+i*native.PERIOD_NS] for i in range(1,native.HORIZON+1)]
        motor, goal = (np.asarray([r[k] for r in future]) for k in ("command_joints","target"))
        targets = motor[:native.EXECUTE_STEPS,6:].sum(axis=1)
        initial = native.axes(Rotation.from_quat(state[3:7]),reference)
        last = native.axes(Rotation.from_quat(goal[native.EXECUTE_STEPS-1,3:7]),reference)
        distance = np.linalg.norm(state[:3]-witness[:3])
        end_distance = np.linalg.norm(goal[native.EXECUTE_STEPS-1,:3]-witness[:3])
        if (predicted < grip and state[7]>=.82*native.MAX_GAP_M and targets.min()>=state[7]-.001 and
                .040 <= distance <= .255 and
                (distance-end_distance >= .002 or initial[0]-last[0] >= 1.5)):
            kind = "hold_open_and_align"
        elif (t>=grip-3e9 and distance<.030 and max(initial)<18. and native.strong_closing(state[7],targets)):
            kind = "close_when_aligned"
        else:
            continue
        if (not native.valid_fk(plant.arm,state[8:],state[:8]) or
                not np.allclose(native.relative_actions(state[:8],goal),w.actions,rtol=0.,atol=1.e-7) or
                any(not native.age_allowed(r,"command_ns",native.MAX_CMD_AGE_NS) for r in future) or
                any(not native.valid_fk(plant.arm,q[:6],p) or abs(q[6:].sum()-p[7])>1.e-7
                    for q,p in zip(motor,goal,strict=True))):
            raise ValueError("The original causal joint command, aperture or geometry differs")
        try:
            clean = motor if kind!="close_when_aligned" or np.max(abs(motor[:,6]-motor[:,7]))<=1.e-7 else (
                native.symmetric_closure(motor,state[7]))
            enc = plant.encode(state[8:],clean)
        except ValueError:
            omitted[kind]+=1
            continue
        if not np.array_equal(clean[:,:6],motor[:,:6]) or not np.array_equal(clean[:,6:].sum(1),motor[:,6:].sum(1)):
            raise ValueError("Do not change the actual six motor targets or total gripper aperture")
        wrist,center = w.tracks
        cameras = {"center":center,"left":tape/part["left"],"right":tape/part["right"]}
        pictures.append(np.stack([native.packed_rgb(wrist),native.optics.project({k:native.packed_rgb(p) for k,p in cameras.items()})]))
        states.append(state)
        labels.append(enc)
        used.extend([wrist,*cameras.values()])
        rows.append(dict(kind=kind,site=case["site"],tree=case["tree"],time_ns=t,distance_mm=1000.*float(distance),
                         reference_rotation_xyzw=reference.as_quat().tolist()))
    tally = Counter(r["kind"] for r in rows)
    if not tally["close_when_aligned"] or tally["hold_open_and_align"]<8:
        raise ValueError(f"Insufficient independently measured local alignment and closure: {tally}")
    pins |= fingerprints([*traces,*used])
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    target = a.output/"alignment_and_closure.npz"
    np.savez_compressed(target,images=np.stack(pictures),state=np.stack(states),actions=np.stack(labels))
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,counts=dict(tally),inputs=pins|fingerprints([target]),
         arrays=str(target),omitted=dict(omitted),actual_stem_grip=True,actual_stem_detachment=True,
         complete_custody=False,standalone_training_admission=False,
         scope="Auxiliary witnessed pre-carry alignment and closure. Drop every failed carrying, release and later action."))
    print(json.dumps(dict(counts=tally,omitted=omitted,complete_custody=False)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("verify","export"))
    for key in ("manifest","urdf","output","collection","evidence"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key in ("manifest","urdf","output"))
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode=="verify":
        if not a.collection or not a.key:
            p.error("Provide the physical recording and original trial key")
        certify(a)
    else:
        if not a.evidence:
            p.error("Provide an original physical pre-carry receipt")
        run(a)
