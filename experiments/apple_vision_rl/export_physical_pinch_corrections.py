"""Build native action contrasts from verified local correction and true closure tapes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_native_pinch_axis_curriculum import axes,contact_pose
from .build_orchard_panorama import joined,packed_rgb
from .continuous_chunk import EXECUTE_STEPS,HORIZON,MAX_CMD_AGE_NS,MAX_GAP_M,PERIOD_NS,relative_actions
from .continuous_dataset import age_allowed,read_windows,sha256
from .continuous_joint_observation import index_frames,recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .project_verified_jaw_closure import strong_closing,symmetric_closure


SCHEMA="native-physical-local-pinch-contrast-v1"


def no_early_contact(path,end_ns):
    samples=0
    for line in path.read_text().splitlines():
        row=json.loads(line)
        if round(row["sim_s"]*1.e9)>end_ns:
            break
        samples+=1
        for x,y,*_ in row["contacts"]:
            for child,obstacle in ((x,y),(y,x)):
                if "::manipulator_" in child and (obstacle.endswith(("::fruit_body","::grasp_stem")) or
                                                  "orchard_geometry::" in obstacle):
                    raise ValueError("The local correction must occur before any tissue or tree contact")
    if samples<10:
        raise ValueError("The pre-contact observer tape is missing")


def export(a):
    bank=read(a.manifest)
    blocked={r["tree"] for r in bank["rows"] if r["split"]!="train"}
    allowed={(r["tree"],r["site"]) for r in bank["rows"] if r["split"]=="train"}
    plant=NativeChunk(a.urdf)
    pins=fingerprints([a.manifest,a.urdf,Path(__file__)])
    images,states,labels,rows=[],[],[],[]
    rejected=Counter()
    for source in sorted(a.collection.glob("trials/*/verified_perturbed_to_tray.json")):
        doc=read(source)
        if (doc["schema"]!="original-physical-open-pinch-pose-correction-v1" or doc["complete_route"] or
                doc["tree"] in blocked or (doc["tree"],doc["site"]) not in allowed):
            raise ValueError("Only training trees with full original physical custody may be exported")
        base=source.parent
        if sha256(base/"scene/vehicle.urdf")!=pins[str(a.urdf)]:
            raise ValueError("Changed mounted tool geometry")
        signed=doc["signed"]
        require_hashes(signed)
        ready,finished,physical=map(read,(base/"visited_stage.json",base/"joint_pose_correction.json",base/"physical_pick.json"))
        start,end=ready["ready_ns"],finished["stamp_ns"]
        grip=round(physical["grip"]["sim_s"]*1.e9)
        if not (start<end<grip and ready["measured_roll_rad"]>.25 and
                finished["terminal_angle_rad"]<=.04 and finished["terminal_translation_m"]<=.005):
            raise ValueError("Measured local correction and actual closure are not recorded in order")
        stream=base/"native_gripper_contact.jsonl"
        no_early_contact(stream,end)
        tape=Path(doc["episode"])
        camera,side=map(index_frames,(tape/"samples.jsonl",tape/"side_lenses.jsonl"))
        close=Rotation.from_quat(contact_pose(grip,camera)[3:7])
        _,local=plant.arm.pose(finished["terminal_joints"][:6])
        windows,_=read_windows(tape,HORIZON)
        for w in windows:
            t=w.stamp_ns
            joint_sequence_end=t+EXECUTE_STEPS*PERIOD_NS
            if not (start<=t and joint_sequence_end<=end or grip-3e9<t<grip and joint_sequence_end<=grip+100_000_000):
                continue
            state=recorded_state(w)
            original=camera[t]
            pair=joined(original,side[t],t) if t in side else None
            if pair is None:
                continue
            future=[camera[t+i*PERIOD_NS] for i in range(1,HORIZON+1)]
            command=np.asarray([r["command_joints"] for r in future])
            goal=np.asarray([r["target"] for r in future])
            width=command[:EXECUTE_STEPS,6:].sum(1)
            if joint_sequence_end<=end:
                if state[7]<.82*MAX_GAP_M or width.min()<state[7]-.001:
                    continue
                first=axes(Rotation.from_quat(state[3:7]),local)[0]
                last=axes(Rotation.from_quat(goal[EXECUTE_STEPS-1,3:7]),local)[0]
                if first<8. or first-last<1.5:
                    continue
                mode,reference="hold_open_and_align",local
            elif strong_closing(state[7],width) and max(axes(Rotation.from_quat(state[3:7]),close))<16.:
                mode,reference="close_when_aligned",close
            else:
                continue
            if (not valid_fk(plant.arm,state[8:],state[:8]) or
                    not np.allclose(relative_actions(state[:8],goal),w.actions,atol=1.e-7,rtol=0.) or
                    any(not age_allowed(r,"command_ns",MAX_CMD_AGE_NS) for r in future) or
                    any(abs(q[6:].sum()-r[7])>1.e-7 or not valid_fk(plant.arm,q[:6],r)
                        for q,r in zip(command,goal,strict=True))):
                raise ValueError("Timestamped geometry and native action certification changed")
            try:
                clean=command if mode!="close_when_aligned" or np.max(abs(command[:,6]-command[:,7]))<=1.e-7 else (
                    symmetric_closure(command,state[7]))
                native=plant.encode(state[8:],clean)
            except ValueError:
                rejected[mode]+=1
                continue
            if not np.array_equal(clean[:,:6],command[:,:6]) or not np.array_equal(clean[:,6:].sum(1),command[:,6:].sum(1)):
                raise ValueError("Must preserve the exact observed six-axis and total jaw targets")
            wimg,front=w.tracks
            left,right=tape/pair["left"],tape/pair["right"]
            if any(str(p) not in signed for p in (wimg,front,left,right)):
                raise ValueError("Every supervised camera ray must be physically recorded and signed")
            panoramic=optics.project({k:packed_rgb(p) for k,p in (("center",front),("left",left),("right",right))})
            images.append(np.stack((packed_rgb(wimg),panoramic)))
            states.append(state)
            labels.append(native)
            rows.append(dict(kind=mode,tree=doc["tree"],site=doc["site"],time_ns=t,proof=str(source),
                             reference_rotation_xyzw=reference.as_quat().tolist()))
        pins|=signed|fingerprints([source,stream])
    counts=Counter(r["kind"] for r in rows)
    if not (counts["hold_open_and_align"] and counts["close_when_aligned"]):
        raise ValueError(f"The physical dataset must include both phases; got {counts}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    blob=a.output/"native_pinch_pose_examples.npz"
    np.savez_compressed(blob,images=np.stack(images),actions=np.stack(labels),state=np.stack(states))
    trees={k:len({r["tree"] for r in rows if r["kind"]==k}) for k in counts}
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,counts=dict(counts),trees=trees,arrays=str(blob),
        rejected=dict(rejected),inputs=pins|fingerprints([blob]),
        scope="Witnessed training pictures and motor actions, no geometric reference sent to inference."))
    print(json.dumps(dict(counts=counts,trees=trees,rejected=rejected)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","urdf","collection","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    export(p.parse_args())
