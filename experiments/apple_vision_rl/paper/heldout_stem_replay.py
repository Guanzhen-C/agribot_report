"""Compare frozen stem observations on the exact held-out mobile close frames."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .approach_capture import fingerprints, require_hashes
from .contact_protocol import CLOSE_M, OPEN_M
from .heldout_missions import plans
from .heldout_results import unique
from .joint_stations import read, save
from .stem_axis import jaw_intercept, stem_in_shell
from .stem_axis_benchmark import load_models
from .stem_center_line import MAX_SHIFT_M
from .stem_transport_data import FULL_M, input_only, progress, rgbd
from .stem_transport_fit import estimate, get_terminal, with_maps


METHODS = ("none","terminal","untransported","early_only","early_verified","dual","persistent")


def reference(path, model):
    sdf = path/"scene/world.sdf"
    manifest = path/"scene/rdk/mission.json"
    actor = ET.parse(sdf).find(f"world/model[@name='{model}']")
    pose = list(map(float,actor.findtext("pose").split()))
    geometry = actor.find("link/collision[@name='grasp_stem']/geometry/cylinder")
    stem = read(manifest)["training_fruit_stem_m"][model]
    return [*pose[:3],*Rotation.from_euler("xyz",pose[3:]).as_quat()],stem,float(geometry.findtext("radius")),(sdf,manifest)


def matched_close(path, close):
    frames = (rgbd(p) for p in (path/"whole_task/raw").glob(f"step_{close['step']:02d}*.npz"))
    matched, = [frame for frame in frames if frame["stamp"]==close["wrist_stamp_ns"]]
    return matched


def episode(path, registration, mode, used):
    events = read(path/"harvest.json")["events"]
    bound = unique(events,"paper_visual_target_bound",site=registration["site"])
    if not bound:
        return None
    model = bound["model"]
    close = unique(events,"task_policy_step",action="CLOSE",guard_state="at_stem",accepted=True,model=model)
    earlier = unique(events,"paper_stem_temporal_anchors",mode=mode)
    if close is None or earlier is None or not all(k in earlier for k in ("original_frame","middle_frame")):
        return None
    early,mid = (rgbd(Path(earlier[key])) for key in ("original_frame","middle_frame"))
    end = matched_close(path,close)
    if not (early["stamp"]<mid["stamp"]<end["stamp"] and all(
            np.max(np.abs(np.asarray(f["jaws"])-OPEN_M))<.0004 for f in (early,mid,end))):
        raise ValueError("Stem replay requires the ordered measured open-jaw observations, before correction")
    native,stem,radius,scene_paths = reference(path,model)
    observed = unique(events,"paper_stem_mobile_axis")
    after = None
    displacement = None
    if observed is not None and observed.get("accepted"):
        require_hashes({observed["frame"]:observed["frame_sha256"],observed["after_frame"]:observed["after_sha256"]})
        if observed["frame"]!=end["path"]:
            raise ValueError("Replay terminal image differs from the image used before the learned shift")
        redo = rgbd(Path(observed["after_frame"]))
        after = jaw_intercept(stem_in_shell(native,stem,redo["tcp"],redo["base"]))
        displacement = observed["actual_local_m"][1]
        used.update(fingerprints([Path(redo["path"])]))
    used.update(fingerprints([path/"harvest.json",*scene_paths,*(Path(f["path"]) for f in (early,mid,end))]))
    pretruth = jaw_intercept(stem_in_shell(native,stem,end["tcp"],end["base"]))
    frames = dict(early=input_only(early,FULL_M),middle=input_only(mid,FULL_M-progress(early,mid)),
                  terminal=input_only(end,None))
    return dict(key=f"{registration['tree']}:{mode}",tree=registration["tree"],site=registration["site"],mode=mode,
                frames=frames,pretruth=pretruth,posttruth=after,actual_shift_m=displacement,ideal_half_gap_m=radius-CLOSE_M,
                measured_stage_displacement=earlier["advance_m"])


def compare(args):
    protocol = plans(args.study)
    records = read(args.audit)
    require_hashes(records["inputs"])
    if records["inputs"].get(str(args.study/"trial_plan.json")) is None:
        raise ValueError("Use the native audit for this study")
    if args.fit.resolve() not in map(Path,protocol["inputs"]):
        raise ValueError("Only replay the model frozen for the original holdout")
    fit = read(args.fit)
    require_hashes(fit["plan"])
    head = fit["heads"][fit["selected"]]
    early = load_models(head,"cpu")
    terminal, terminal_cutoff = get_terminal(Path(fit["late"]))
    used = fingerprints([Path(__file__),args.fit,args.audit,args.centering])|fit["plan"]
    geometry = read(args.centering)
    require_hashes(geometry["inputs"])
    min_move = geometry["geometry"]["target_m"]
    episodes, excluded = [], []
    registrations = {r["tree"]:r for r in protocol["cohort"]}
    for record in records["attempts"]:
        tree,mode = record["tree"],record["mode"]
        path = args.study/"runs"/f"tree_{tree:03d}_{mode}"
        if record["stage"] in ("startup","startup_or_navigation","unmeasured","ingress","wrong_target"):
            excluded.append(dict(tree=tree,mode=mode,stage=record["stage"]))
            continue
        try:
            item = episode(path,registrations[tree],mode,used)
        except ValueError as exc:
            excluded.append(dict(tree=tree,mode=mode,stage=record["stage"],reason=str(exc)))
            continue
        if item is not None:
            episodes.append(item)
        else:
            excluded.append(dict(tree=tree,mode=mode,stage=record["stage"],reason="No matched optical close sequence"))
    views = with_maps(episodes,early,terminal,terminal_cutoff)
    table = []
    for item in episodes:
        output = {k:v for k,v in item.items() if k!="frames"}
        methods = {}
        for method in METHODS:
            reading = estimate(views[item["key"]],head["cutoff"],method)
            offset = reading["offset_m"] if reading["valid"] else 0.
            movement = float(np.clip(offset,-MAX_SHIFT_M,MAX_SHIFT_M)) if abs(offset)>min_move else 0.
            methods[method] = dict(valid=reading["valid"],proposal_m=movement,ideal_nominal_residual_m=abs(item["pretruth"]-movement))
        output["methods"] = methods
        table.append(output)
    save(args.output,dict(sources=used,excluded=excluded,rows=table,
         scope="No offline prediction was executed. Intercepts use the nominal attached native stem and measured TCP/base only as evaluation references."))
    print(json.dumps([dict(tree=r["tree"],mode=r["mode"],nominal_mm=r["pretruth"]*1e3,post_mm=None if r["posttruth"] is None else r["posttruth"]*1e3,
                          method_residual_mm={k:round(v["ideal_nominal_residual_m"]*1e3,3) for k,v in r["methods"].items()})
                      for r in table]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study","audit","fit","centering","output"):
        p.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    torch.set_num_threads(2)
    compare(p.parse_args())


if __name__=="__main__":
    main()
