"""Apply a frozen terminal head to signed native frames without commanding motion."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .heldout_stem_replay import reference
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_terminal_consensus import NAMES, SCHEMA, Picture, forecast, inputs, judge, network, two_axes
from .stem_axis import surface_labels, stem_in_shell
from .stem_axis_benchmark import maps
from .stem_transport import corroborate
from .stem_transport_data import input_only, rgbd
from .stem_transport_fit import get_terminal


def ensembles(spec):
    item = {name:[] for name in NAMES}
    require_hashes(spec["checkpoints"])
    for file in sorted(spec["checkpoints"]):
        attr = next(k for k in NAMES if Path(file).name.startswith(k+"_"))
        with np.load(file,allow_pickle=False) as f:
            saved = {k:torch.from_numpy(f[k]) for k in f.files}
        mod = network(saved["0.weight"].shape[1])
        mod.load_state_dict(saved)
        item[attr].append(mod.eval())
    if any(len(v)!=3 for v in item.values()):
        raise ValueError("Incomplete frozen terminal ensemble")
    return item


def receipt(path, stage, source, late):
    report = path/"harvest.json"
    if not report.is_file():
        return [], {}
    events = read(report)["events"]
    model = unique(events,"paper_visual_target_bound")
    patches = unique(events,"paper_stem_mobile_axis")
    data = unique(events,"paper_stem_temporal_anchors")
    if not (model and patches and data and len(data["anchors"])==2):
        return [],fingerprints([report])
    axes = data["anchors"]
    require_hashes({a["path"]:a["sha256"] for a in axes})
    obj,span,_,scene = reference(path,model["model"])
    prior = fingerprints([report,*scene])|{a["path"]:a["sha256"] for a in axes}
    observed = [(slot,patches[label],patches[sig]) for slot,label,sig in
                (("before","frame","frame_sha256"),("after","after_frame","after_sha256")) if label in patches]
    results = []
    for slot,filename,sha in observed:
        require_hashes({filename:sha})
        prior[filename] = sha
        hint = input_only(rgbd(Path(filename)),None)
        geometric = two_axes(axes,hint,live=True)
        net,cutoff = late
        old, = maps(net,"depth_mask",[hint],"cpu")
        line = stem_in_shell(obj,span,hint["tcp"],hint["base"])
        truth = surface_labels(hint["xyz"],hint["roi"],line)
        eligible = hint["roi"]&(hint["xyz"][...,0]>=-.026)&(hint["xyz"][...,0]<=-.008)
        native = corroborate(line,hint|dict(prob=truth,cutoff=.5))
        results.append(Picture(source["tree"],dict(cohort=stage,method=source["method"],
           site=source["mobile"]["binding"]["site"],stage=slot,file=filename),axes,inputs(hint,old,geometric),
           hint,truth,old,cutoff,geometric,native["verified"],eligible))
    return results,prior


def run(model_path, prior_root, repeat_root, output):
    torch.set_num_threads(2)
    spec = read(model_path)
    if spec["schema"]!=SCHEMA:
        raise ValueError("Unknown frozen verifier")
    require_hashes(spec["inputs"])
    fit = Path(spec["stem_fit"])
    base = Path(read(fit)["late"])
    late = get_terminal(base)
    types = ensembles(spec)
    bound = {t for label in ("fit_trees","threshold_trees") for t in spec[label]}
    sources = fingerprints([Path(__file__),model_path,fit,base])
    rows, omitted = [], []
    for role, root in (("prospective_original",prior_root),("same_tree_repair",repeat_root)):
        report = root/("verified_pairs.json")
        if not report.is_file() and role=="prospective_original":
            report = root.parent/"verified_pairs.json"
        config = read(report)
        require_hashes(config["inputs"])
        sources |= fingerprints([report])
        for source in config["runs"]:
            if source["status"]!="tested":
                raise ValueError("A missing run is not a negative terminal example")
            tree = source["tree"]
            if tree in bound:
                raise ValueError("Recorded terminal images overlap fitting or threshold trees")
            directory = root/f"tree_{tree:03d}"/source["method"]/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"
            group, information = receipt(directory,role,source,late)
            if not group:
                omitted.append(dict(cohort=role,tree=tree,method=source["method"],recorded_terminal_alignment=False))
            sources |= information
            rows.extend(group)
    pred = forecast(rows,types)
    scored = {name:judge(rows,pred,name,cutoff) for name,cutoff in spec["cutoffs"].items()}
    save(output,dict(inputs=sources,rows=scored,omitted=omitted,
                     scope="Counterfactual offline scores on each exact original native frame. No model used to run this "
                           "motion; native geometry is evaluation only, not counterfactual hidden-stem supervision."))
    print(json.dumps([dict(method=name,frames=len(group),passes=sum(r["passed"] for r in group),
                            native_supports=sum(r["verified_truth"] for r in group))
                      for name,group in scored.items()]),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("model","previous","repeat","output"):
        p.add_argument("--"+a,type=lambda s:Path(s).resolve(),required=True)
    v = p.parse_args()
    run(v.model,v.previous,v.repeat,v.output)


if __name__=="__main__":
    main()
