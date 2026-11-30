"""Measure same-camera side-ray utility on untouched physical demonstrations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import orchard_overview_panorama as optics
from .build_orchard_panorama import joined, packed_rgb
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS, index_frames, recorded_state
from .fit_continuous_custody_mix import audited_case
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read,save


def compose(delta):
    current = Rotation.identity()
    for row in delta:
        current = Rotation.from_rotvec(row)*current
    return current


def score(predicted,target):
    p,q = predicted[:4],target[:4]
    return [float(np.linalg.norm((p[:,:3]-q[:,:3]).sum(axis=0))*1000.),
            float((compose(p[:,3:6])*compose(q[:,3:6]).inv()).magnitude()*1000.),
            float(np.abs(p[:,6]-q[:,6]).mean()*1000.)]


def capture(a,layout,withheld):
    inventory = {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    sources = [a.wave,*a.retry]
    all_clips, pins = [],fingerprints([a.inventory,*(p/"protocol.json" for p in sources),Path(__file__)])
    roots = [path for source in sources for path in sorted(source.glob("trials/*/verified_stow_to_tray.json"))]
    seen = set()
    for path in roots:
        actual,evidence = audited_case(path,inventory)
        if actual["tree"] not in withheld or actual["tree"] in seen:
            raise ValueError("Held evidence must come from distinct trees absent from training")
        seen.add(actual["tree"])
        tape = Path(read(path)["episode"])
        main,other = tape/"samples.jsonl",tape/"side_lenses.jsonl"
        samples,side = index_frames(main),index_frames(other)
        for stage,windows in actual["groups"].items():
            eligible = []
            for w in windows:
                t = w.stamp_ns
                files = joined(samples[t],side[t],t) if t in side else None
                if files is None:
                    continue
                try:
                    state = recorded_state(w)
                    layout.normalize(state[8:])
                except ValueError:
                    continue
                eligible.append((state,w,files))
            for idx in np.linspace(0,len(eligible)-1,min(len(eligible),10),dtype=int):
                state,w,files = eligible[idx]
                wrist,center = w.tracks
                views = {k:tape/v for k,v in files.items()}|{"center":center}
                all_clips.append((actual["site"],stage,state,w.actions,wrist,views))
                pins |= fingerprints([wrist,*views.values()])
        pins |= evidence|fingerprints([main,other])
    if len({r[0] for r in all_clips})<2:
        raise ValueError("Fewer than two independent synchronized full demonstrations")
    require_hashes(pins)
    return all_clips,pins


def run(a):
    train = read(a.training/"manifest.json")
    from_truth = read(a.wave/"protocol.json")
    if from_truth.get("purpose")!="held_original_evaluation_only":
        raise ValueError("Use the prespecified evaluation-only physical camera cohort")
    for retry in a.retry:
        receipt = read(retry/"protocol.json")
        if (receipt.get("purpose")!=from_truth["purpose"] or Path(receipt["registered_primary"])!=a.wave
                or receipt["evaluated_trees"]!=from_truth["evaluated_trees"]):
            raise ValueError("A secondary capture must preserve the same independent cohort")
    registered = train["overview_panorama"]
    start = read(a.fit)["results"][TCP_AND_JOINTS]
    if registered!=optics.document() or start["overview_panorama"]!=registered:
        raise ValueError("Use same registered pixel contract, not an older front-only checkpoint")
    held = set(from_truth["evaluated_trees"])
    if held & {r["tree"] for r in train["rows"] if r["split"]=="train"}:
        raise ValueError("Physical side comparison was not disjoint from training")
    require_hashes({start["weights"]:start["weights_sha256"]})
    layout = JointLayout.from_document(train["layout"])
    frames,pins = capture(a,layout,held)
    pins |= fingerprints([a.training/"manifest.json",a.fit,Path(start["weights"]),Path(optics.__file__)])
    model = JointStateSmolVLA(a.device,layout,TCP_AND_JOINTS)
    model.restore(Path(start["weights"]))
    model.policy.eval()
    metrics = defaultdict(list)
    for k in range(0,len(frames),4):
        packet = frames[k:k+4]
        pictures = [[],[]]
        for _,_,_,_,wrist,paths in packet:
            channels = {name:packed_rgb(path) for name,path in paths.items()}
            wrist = packed_rgb(wrist)
            pictures[0].append(np.stack((wrist,optics.project({"center":channels["center"]}))))
            pictures[1].append(np.stack((wrist,optics.project(channels))))
        state = np.asarray([x[2] for x in packet])
        out = []
        with torch.no_grad():
            for condition in pictures:
                out.append(model.predict(np.asarray(condition),state,[PROMPT]*len(packet),
                                         generator=torch.Generator().manual_seed(46683+k)))
        for i,(site,stage,_,truth,*_) in enumerate(packet):
            metrics[(site,stage)].append([score(condition[i],truth) for condition in out])
    rows = [dict(site=site,stage=stage,n=len(v),central_average=np.mean(v,axis=0)[0].tolist(),
             three_view_average=np.mean(v,axis=0)[1].tolist()) for (site,stage),v in sorted(metrics.items())]
    require_hashes(pins)
    save(a.output,dict(results=rows,windows=len(frames),inputs=pins,units=["mm","mrad","jaw mm"],
        scope="Same weights, wrist, state, text and sampling noise; actual independent demonstrations. Offline action forecast, not a successful pick."))
    print(json.dumps(dict(windows=len(frames),sites=sorted({r[0] for r in frames}),matched=len(rows))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("training","wave","inventory","fit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--retry",type=lambda s:Path(s).resolve(),action="append",default=[])
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    torch.set_num_threads(2)
    run(p.parse_args())
