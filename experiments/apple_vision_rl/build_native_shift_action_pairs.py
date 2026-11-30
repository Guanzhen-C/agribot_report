"""Match true early native actions at independently verified same-fruit parking stations."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import torch

from .build_native_pinch_axis_curriculum import contact_pose
from .build_panorama_visible_contacts import local_pixel, supported
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .continuous_joint_observation import index_frames
from .continuous_rgb_targets import sized_rgb
from .native_fk_loss import TrajectoryFK
from .native_joint_chunk import SCHEMA as NATIVE
from .orchard_overview_panorama import SCOPE, document
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SCHEMA = "measured-original-same-fruit-visual-action-contrast-v1"
EARLY = {"launch", "approach", "curved_approach"}


def matched(state_a, state_b, motion_a, motion_b, support_a, support_b):
    joint = np.abs(state_a[:,None,8:]-state_b[None,:,8:]).max(-1)
    tcp = np.linalg.norm(state_a[:,None,:3]-state_b[None,:,:3],axis=-1)
    gap = np.abs(state_a[:,None,7]-state_b[None,:,7])
    divergence = np.linalg.norm(motion_a[:,None]-motion_b[None,:],axis=-1)
    considered = (joint<=.14)&(tcp<=.055)&(gap<=.001)&(divergence>=.012)
    valid = considered&support_a[:,None]&support_b[None,:]
    cost = tcp/.055 + joint/.14 + gap/.001 - np.minimum(divergence/.012,3.)*.15
    i,j = linear_sum_assignment(np.where(valid,cost,1.e4))
    chosen = [(int(l),int(r)) for l,r in zip(i,j,strict=True) if valid[l,r]]
    return chosen,dict(candidate_motion_pairs=int(considered.sum()),two_visible_views=int(valid.sum()))


def exposure(stream, spans):
    packed = []
    for k,(pos,length) in enumerate(spans):
        stream.seek(int(pos))
        with Image.open(BytesIO(stream.read(int(length)))) as im:
            rgb = np.asarray(im.convert("RGB"))
            packed.append(sized_rgb(rgb) if k==0 else rgb.transpose(2,0,1))
    output = np.stack(packed)
    if output.shape!=(2,3,256,256):
        raise ValueError("This action data was not captured with the original dual observation contract")
    return output


def physical(rec):
    path = Path(rec["proof"])
    truth = path.with_name("physical_pick.json")
    proof,data = read(path),read(truth)
    if (rec["site"]!=proof["site"] or rec["tree"]!=proof["tree"] or proof["complete_route"] is not False or
            proof["episode"]!=rec["recording"] or len(proof["tray_witnesses"])<5 or data["site"]!=rec["site"] or
            data["grip"]["fruit"]!=data["model"] or data["break_event"]["fruit"]!=data["model"]):
        raise ValueError("Geometry has to come from physical custody of this same original apple")
    tape = Path(rec["recording"])/"samples.jsonl"
    require_hashes(proof["signed"])
    point = contact_pose(round(data["grip"]["sim_s"]*1.e9),index_frames(tape))[:3]
    base = np.asarray(data["base_in_world"])
    return proof, data, np.asarray(point), base, fingerprints([path,truth,tape])|proof["signed"]


def gather(a):
    manifest = a.data/"manifest.json"
    rowfile = a.data/"panorama_admission.json"
    doc, physical_rows, labels, actor = map(read,(manifest,rowfile,a.labels,a.baseline))
    if (labels["schema"]!=NATIVE or Path(labels["source_manifest"])!=manifest or doc["layout"]!=actor["layout"]
            or doc.get("overview_panorama")!=document() or actor.get("overview_panorama")!=document()):
        raise ValueError("Use the unchanged measured policy and independently certified native actions")
    inputs = fingerprints([manifest,rowfile,a.labels,a.baseline,a.urdf,Path(__file__)])
    inputs |= {str(a.data/k):v for k,v in doc["bundles"].items()}
    for part in (labels["inputs"],physical_rows["inputs"]):
        if any(inputs[k]!=part[k] for k in inputs.keys()&part.keys()):
            raise ValueError("Action and recording provenance conflicts")
        inputs |= part
    require_hashes(inputs)
    held = {r["tree"] for r in actor["rows"] if r["split"]!="train"}
    allowed = {(r["site"],r["tree"]) for r in actor["rows"] if r["split"]=="train"}
    with np.load(a.data/"actions.npz",allow_pickle=False) as f, np.load(labels["arrays"],allow_pickle=False) as n:
        state,offsets,acts,eligible = f["state"],f["offsets"],n["labels"],n["eligible"]
    model = TrajectoryFK(a.urdf)
    indices = defaultdict(list)
    for i,row in enumerate(doc["rows"]):
        if eligible[i] and row["stage"] in EARLY and row["scope"]==SCOPE and state[i,7]>=.8*MAX_GAP_M:
            indices[row["tape"]].append(i)

    @torch.inference_mode()
    def example(rec,point,base,stream):
        ids = np.array(indices[rec["recording"]],dtype=int)
        if any((doc["rows"][i]["split"],doc["rows"][i]["site"],doc["rows"][i]["tree"])!=
               ("train",rec["site"],rec["tree"]) for i in ids):
            raise ValueError("Source frame outside the split or original fruit")
        future,_ = model(model.joints(torch.from_numpy(state[ids,8:]),torch.from_numpy(acts[ids,:EXECUTE_STEPS])))
        last = future[:,-1].numpy()
        d = last-state[ids,:3]
        direct = np.linalg.norm(point-state[ids,:3],axis=-1)-np.linalg.norm(point-last,axis=-1)
        keep = (direct>=.001)&(np.linalg.norm(d,axis=-1)>=.007)
        ids,d = ids[keep],d[keep]
        rgb = np.stack([exposure(stream,offsets[i]) for i in ids])
        mark = local_pixel(point,base,base)
        valid = np.asarray([supported(images[1],mark) for images in rgb])
        return ids,d,rgb,valid

    selected,stats,x,s,y = [],[],[],[],[]
    with (a.data/"camera_jpeg.bin").open("rb") as stream:
        for moved in physical_rows["pose_shift_recordings"]:
            tree,site = moved["tree"],moved["site"]
            if tree in held or (site,tree) not in allowed or moved["physical_scope"]!="complete":
                raise ValueError("A held or unconfirmed site must never enter training")
            nominal, = (r for r in physical_rows["recordings"] if r["site"]==site and r["tree"]==tree
                        and "measured_xy_shift_m" not in r)
            pm,dm,tm,bm,im = physical(moved)
            pn,dn,tn,bn,ip = physical(nominal)
            if pm["reference"]!=pn["reference"] or dm["model"]!=dn["model"] or pn["offset"]!=[0.,0.,0.]:
                raise ValueError("Matched action comparison requires the same original fruit and a real nominal pass")
            old_world,new_world = (b[:3]+Rotation.from_quat(b[3:]).apply(t) for b,t in ((bn,tn),(bm,tm)))
            if np.linalg.norm(old_world-new_world)>.05 or np.linalg.norm(bn[:2]-bm[:2])<.05:
                raise ValueError("Actual apple or nominal/displaced geometry do not match the registered experiment")
            inputs |= im|ip
            i,d0,rgb0,v0 = example(nominal,tn,bn,stream)
            j,d1,rgb1,v1 = example(moved,tm,bm,stream)
            pairs,summary = matched(state[i],state[j],d0,d1,v0,v1)
            stats.append(dict(site=site,tree=tree,nominal_early=len(i),shifted_early=len(j),matched=len(pairs),**summary))
            for l,r in pairs:
                a0,a1 = int(i[l]),int(j[r])
                selected.append(dict(site=site,tree=tree,source_indices=[a0,a1],
                    source_tapes=[nominal["recording"],moved["recording"]],
                    source_times_ns=[doc["rows"][k]["time_ns"] for k in (a0,a1)],
                    displacement_difference_mm=float(1000.*np.linalg.norm(d0[l]-d1[r]))))
                x.append(np.stack((rgb0[l],rgb1[r])))
                s.append(state[[a0,a1]])
                y.append(acts[[a0,a1]])
    if len({r["tree"] for r in selected})<2 or len(selected)<8:
        raise ValueError(f"Not enough same-fruit physically distinct visible pairs: {stats}")
    require_hashes(inputs)
    a.output.mkdir(parents=True,exist_ok=False)
    bank = a.output/"paired_actions.npz"
    x,s,y = map(np.stack,(x,s,y))
    if y.shape!=(len(selected),2,HORIZON,7):
        raise ValueError("The original seven-axis native action labels changed")
    np.savez_compressed(bank,images=x,state=s,actions=y)
    save(a.output/"dataset.json",dict(schema=SCHEMA,cohorts=stats,pairs=selected,arrays=str(bank),
         inputs=inputs|fingerprints([bank]),scope="Same original fruit after physically distinct real parks, matched by measured body state. "
         "The paired data contain only original streams, measured arm state and original recorded action, not target coordinates."))
    print(json.dumps(dict(pairs=len(selected),cohorts=stats)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","baseline","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    gather(p.parse_args())
