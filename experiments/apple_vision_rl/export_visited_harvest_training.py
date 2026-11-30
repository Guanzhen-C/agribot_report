"""Encode only witnessed four-camera off-target-to-tray data as native VLA actions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_orchard_panorama import joined,packed_rgb
from .continuous_chunk import EXECUTE_STEPS,HORIZON,MAX_CMD_AGE_NS,PERIOD_NS,relative_actions
from .continuous_dataset import age_allowed,read_windows,sha256
from .continuous_joint_observation import index_frames,recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .project_verified_jaw_closure import strong_closing,symmetric_closure
from .project_verified_jaw_release import symmetric_total


SCHEMA="native-verified-visited-to-tray-training-v1"


def stage(ns,feedback,targets,times):
    grip,broken,release,opened,deposit=times
    jaw=targets[:EXECUTE_STEPS,6:].sum(1)
    if ns<grip:
        return "close" if ns>=grip-5e9 and strong_closing(feedback,jaw) else "approach_recovery"
    if ns<broken:
        return "twist"
    if ns<release-EXECUTE_STEPS*PERIOD_NS:
        return "carry"
    if ns<opened+2e8 and jaw.max()>feedback+.001:
        return "open"
    return "return" if ns>=deposit else None


def build(a):
    manifest=read(a.manifest)
    held={r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    training={(r["site"],r["tree"]) for r in manifest["rows"] if r["split"]=="train"}
    if manifest["overview_panorama"]!=optics.document():
        raise ValueError("The early recovery cameras must be in the original calibrated convention")
    arm=NativeChunk(a.urdf)
    pins=fingerprints([a.manifest,a.urdf,Path(__file__)])
    views,states,commands,rows=[],[],[],[]
    rejected=Counter()
    for path in a.proof:
        doc=read(path)
        folder=path.parent
        if (doc["schema"]!="original-vla-visited-full-teacher-harvest-v1" or doc["complete_route"] or
                doc["tree"] in held or (doc["site"],doc["tree"]) not in training or
                sha256(folder/"scene/vehicle.urdf")!=pins[str(a.urdf)]):
            raise ValueError("Require full training-only original custody and the registered joint actuator layout")
        anchors=doc["signed"]
        require_hashes(anchors)
        physical=read(folder/"physical_pick.json")
        rehearsal=read(folder/"physical_carry_verified.json")
        registry=read(folder/"visited_stage.json")
        still=physical["tray_positions"][0][0]
        times=tuple(round(t*1.e9) for t in (physical["grip"]["sim_s"],physical["break_event"]["sim_s"],
            rehearsal["release"]["sim_time"],physical["opening"]["sim_s"],still))
        if not registry["ready_ns"]<times[0]<times[1]<times[2]<=times[3]<times[4]:
            raise ValueError("The actual transition boundaries must be in recorded physical order")
        tape=Path(doc["episode"])
        sampled,side=map(index_frames,(tape/"samples.jsonl",tape/"side_lenses.jsonl"))
        windows,_=read_windows(tape,HORIZON)
        for w in windows:
            t=w.stamp_ns
            pair=joined(sampled[t],side[t],t) if t in side else None
            if pair is None or t<registry["ready_ns"]:
                continue
            state=recorded_state(w)
            future=[sampled[t+k*PERIOD_NS] for k in range(1,HORIZON+1)]
            joint,p=(np.asarray([f[field] for f in future]) for field in ("command_joints","target"))
            label=stage(t,state[7],joint,times)
            if label is None:
                continue
            if (not valid_fk(arm.arm,state[8:],state[:8]) or
                    any(not age_allowed(f,"command_ns",MAX_CMD_AGE_NS) for f in future) or
                    not np.allclose(relative_actions(state[:8],p),w.actions,rtol=0.,atol=1.e-7) or
                    any(not valid_fk(arm.arm,x[:6],y) or abs(x[6:].sum()-y[7])>1.e-7 for x,y in zip(joint,p,strict=True))):
                raise ValueError("Original physical commands and camera history could not be recovered")
            try:
                if label=="open" and np.max(abs(joint[:,6]-joint[:,7]))>1.e-7:
                    native=symmetric_total(joint)
                elif label=="close" and np.max(abs(joint[:,6]-joint[:,7]))>1.e-7:
                    native=symmetric_closure(joint,state[7])
                else:
                    native=joint
                action=arm.encode(state[8:],native)
            except ValueError:
                rejected[label]+=1
                continue
            if not np.array_equal(native[:,:6],joint[:,:6]) or not np.array_equal(native[:,6:].sum(1),joint[:,6:].sum(1)):
                raise ValueError("Never adjust the original arm targets or total measured gripper command")
            wrist,front=w.tracks
            left,right=tape/pair["left"],tape/pair["right"]
            if any(str(f) not in anchors for f in (wrist,front,left,right)):
                raise ValueError("A physical window cannot be admitted without all four signed camera files")
            panorama=optics.project({k:packed_rgb(f) for k,f in (("center",front),("left",left),("right",right))})
            views.append(np.stack((packed_rgb(wrist),panorama)))
            states.append(state)
            commands.append(action)
            rows.append(dict(tree=doc["tree"],site=doc["site"],time_ns=t,stage=label,proof=str(path)))
        pins|=anchors|fingerprints([path])
    if len(rows)<50 or not any(r["stage"]=="approach_recovery" for r in rows):
        raise ValueError("No material stock-certified recovery epochs")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    data=a.output/"native_visited_to_tray.npz"
    np.savez_compressed(data,images=np.stack(views),state=np.stack(states),actions=np.stack(commands))
    counts=Counter(r["stage"] for r in rows)
    trees={k:len({r["tree"] for r in rows if r["stage"]==k}) for k in counts}
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,counts=dict(counts),trees=trees,arrays=str(data),
        inputs=pins|fingerprints([data]),rejected=dict(rejected),
        scope="Only real four-camera/encoder/command packets; supervision phase tags excluded from runtime."))
    print(json.dumps(dict(counts=counts,trees=trees,rejected=rejected)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--proof",type=lambda s:Path(s).resolve(),action="append",required=True)
    build(p.parse_args())
