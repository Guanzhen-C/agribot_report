"""Append witnessed wider-camera windows without admitting any held scene into training."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

import numpy as np

from .build_coordinate_free_orchard import group, mark_launch, partial_clips
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout, recorded_state
from .fit_continuous_custody_mix import audited_case
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save

WIDE_FOV = math.radians(104.)
WIDE_PREFIX = "wide_"


def lens_checked(trial):
    mission = trial/"scene/rdk/mission.json"
    if not math.isclose(read(mission).get("research_overview_hfov_rad",0.),WIDE_FOV,rel_tol=0.,abs_tol=1.e-8):
        raise ValueError(f"Missing the measured wide-camera calibration in {trial}")
    return mission


def append(a):
    manifest = a.baseline/"manifest.json"
    source, inventory = read(manifest), {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    require_hashes({str(a.baseline/p):h for p,h in source["bundles"].items()})
    layout = JointLayout.from_document(source["layout"])
    accepted = {r["tree"] for r in source["rows"] if r["split"]=="train"}
    withheld = {r["tree"] for r in source["rows"] if r["split"]!="train"}
    if accepted & withheld:
        raise ValueError("The original dataset already overlaps a held tree")
    pins = fingerprints([a.inventory, manifest, Path(__file__)])
    clips = []
    for case in sorted(a.wave.glob("trials/*/verified_stow_to_tray.json")):
        parent = case.parent
        receipt_path = a.wave/"results"/(parent.name+".json")
        report = read(receipt_path)
        if report["exit"] or Path(report["verified"])!=case:
            raise ValueError("A wide pickup must be independently admitted by the whole-trial verifier")
        clip, verified = audited_case(case,inventory)
        proof = read(case)
        require_hashes(proof["signed"])
        pins |= verified | fingerprints([receipt_path,case,lens_checked(parent)])
        rows = mark_launch([(w,group(w,stage)) for stage,items in clip["groups"].items() for w in items],True)
        clips.append((clip["site"],clip["tree"],case,rows,WIDE_PREFIX+"full_task"))
    if not clips:
        raise ValueError("Need at least one complete physical positive before compiling a practice bridge")
    for evidence in a.partial:
        for site,tree,proof,rows,_ in partial_clips(evidence,inventory):
            trial = rows[0][0].tracks[0].parent.parents[1]
            if not trial.is_relative_to(a.wave):
                raise ValueError("A partial capture belongs to another lens or camera setup")
            pins |= fingerprints([lens_checked(trial),evidence])
            clips.append((site,tree,proof,[(w,group(w,s)) for w,s in mark_launch(rows,True)],
                          WIDE_PREFIX+"before_transfer"))
    for _,tree,_,_,_ in clips:
        if tree not in accepted or tree in withheld:
            raise ValueError("Never train on a selected navigation or image holdout")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    rows = list(source["rows"])
    signature = {(r["tape"],r["time_ns"]) for r in rows}
    states,actions,offsets = [],[],[]
    wide_metadata = []
    bank = a.output/"camera_jpeg.bin"
    with bank.open("xb") as dest, (a.baseline/"camera_jpeg.bin").open("rb") as inp:
        shutil.copyfileobj(inp,dest)
        for site,tree,proof,windows,scope in clips:
            for w,stage in windows:
                tape = str(w.tracks[0].parent)
                key = tape,w.stamp_ns
                if key in signature:
                    continue
                try:
                    state = recorded_state(w)
                    layout.normalize(state[8:])
                except (ValueError,KeyError):
                    continue
                signature.add(key)
                offsets.append([])
                for path in w.tracks:
                    rgb = path.read_bytes()
                    offsets[-1].append([dest.tell(),len(rgb)])
                    dest.write(rgb)
                rows.append(dict(site=site,tree=tree,split="train",scope=scope,stage=stage,tape=tape,time_ns=w.stamp_ns))
                states.append(state)
                actions.append(w.actions)
            wide_metadata.append(dict(site=site,tree=tree,proof=str(proof),scope=scope))
    if not states:
        raise RuntimeError("All measured wide windows were inadmissible")
    target = a.output/"actions.npz"
    with np.load(a.baseline/"actions.npz",allow_pickle=False) as bundle:
        np.savez_compressed(target,state=np.concatenate((bundle["state"],states)),
            actions=np.concatenate((bundle["actions"],np.asarray(actions,dtype=np.float32))),
            offsets=np.concatenate((bundle["offsets"],np.asarray(offsets,dtype=np.int64))))
    counts = {k:dict(windows=len(items),trees=len({r["tree"] for r in items}),
                     recordings=len({r["tape"] for r in items}),stages=dict(Counter(r["stage"] for r in items)))
              for k in ("train","validation","test") for items in ([r for r in rows if r["split"]==k],)}
    out = source | dict(rows=rows,counts=counts,bundles={p.name:sha256(p) for p in (bank,target)},
        research_wide_hfov_rad=WIDE_FOV)
    save(a.output/"manifest.json",out)
    save(a.output/"wide_admission.json",dict(base=sha256(manifest),runs=wide_metadata,witnesses=pins,
        counts=dict(Counter(r["scope"] for r in rows if r["scope"].startswith(WIDE_PREFIX))),
        scope="Only actual RGB, joint feedback and demonstrated actions. Wide observations are all training-only, held optics require a live trial."))
    print(json.dumps(dict(added_wide=len(states),train=counts["train"]["windows"],wide_runs=len(wide_metadata)),
                     allow_nan=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    for n in ("baseline","inventory","wave","output"):
        p.add_argument("--"+n,type=path,required=True)
    p.add_argument("--partial",type=path,action="append",default=[])
    append(p.parse_args())
