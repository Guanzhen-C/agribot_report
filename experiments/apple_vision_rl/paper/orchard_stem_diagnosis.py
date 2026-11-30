"""Distinguish hidden stems from mask or temporal precision errors in a recorded motion."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .adaptive_stem_views import choose_pair
from .approach_capture import fingerprints,require_hashes
from .heldout_results import unique
from .heldout_stem_replay import reference
from .joint_stations import read,save
from .mobile_harvest_trials import checked
from .stem_axis import jaw_intercept,stem_in_shell,surface_labels
from .stem_axis_benchmark import maps
from .stem_transport import FRAGMENT_M,persistent
from .stem_transport_data import FULL_M,input_only,progress,rgbd
from .stem_transport_fit import get_terminal,sensed


def visible_support(xyz,roi,line,binary):
    points=xyz[binary&roi]
    dimension=np.subtract(line[1],line[0])
    direction=dimension/np.linalg.norm(dimension)
    axial=(points-line[0])@direction
    patch=roi&(xyz[...,0]>=-.026)&(xyz[...,0]<=-.008)
    return dict(points=len(points),axial_span_m=float(np.ptp(axial)) if len(axial)>1 else 0.,
                terminal_patch_points=int((patch&binary).sum()))


def assess(root,model,earlier,terminal,fit):
    target,stem,_radius,files=reference(root,model)
    start=rgbd(earlier[0])
    optical=[]
    for path in earlier:
        f=rgbd(path)
        d=FULL_M-progress(start,f)
        local=input_only(f,d)
        line=stem_in_shell(target,stem,f["tcp"],f["base"])
        label=surface_labels(local["xyz"],local["roi"],line)
        estimate=sensed(local|dict(prob=label.astype(np.float32)),.5)
        optical.append(dict(path=f["path"],stand_off_m=d,native=visible_support(local["xyz"],local["roi"],line,label),
                            fitted_exact_label=estimate))
    last=rgbd(terminal)
    k=input_only(last,None)
    truth=stem_in_shell(target,stem,last["tcp"],last["base"])
    label=surface_labels(k["xyz"],k["roi"],truth)
    late,cutoff=fit
    measured,=maps(late,"depth_mask",[k],"cpu")
    fp=(measured>=cutoff)&~label
    terminal_truth=k|dict(prob=label.astype(np.float32),cutoff=.5)
    terminal_model=k|dict(prob=measured,cutoff=cutoff)
    return dict(earlier=optical,nominal_axis_m=np.asarray(truth).tolist(),terminal=last["path"],
                native_terminal=visible_support(k["xyz"],k["roi"],truth,label),
                inferred_terminal=visible_support(k["xyz"],k["roi"],truth,measured>=cutoff),
                false_late_pixels=int((k["roi"]&fp).sum()),
                nominal_terminal_jaw_intercept_m=jaw_intercept(truth),agreement_radius_m=FRAGMENT_M,
                exact_label_anchors=[row["fitted_exact_label"] for row in optical]),terminal_truth,terminal_model,files


def run(root, output):
    torch.set_num_threads(2)
    cfg=checked(root)
    rows=[]
    inputs=fingerprints([root/"trial.json",Path(__file__)])
    for trial in cfg["trials"]:
        cur=read(Path(trial["guard"]))
        fit_path=Path(read(Path(cur["centering"]))["fit"])
        fit=read(fit_path)
        require_hashes(fit["plan"])
        trained=get_terminal(Path(fit["late"]))
        for mode in trial["order"]:
            p=root/"runs"/f"tree_{trial['tree']:03d}_{mode}"
            h=p/"harvest.json"
            e=read(h)["events"]
            acquired=unique(e,"paper_visual_target_bound")
            middle=unique(e,"paper_stem_temporal_anchors")
            terminal=unique(e,"paper_stem_mobile_axis")
            if not (acquired and middle and terminal and "original_frame" in middle):
                rows.append(dict(tree=trial["tree"],mode=mode,stage="no_completed_optical_observation"))
                continue
            extras=[r for r in e if r["event"]=="paper_stem_adaptive_view"]
            early=[Path(middle["original_frame"]),Path(middle["middle_frame"]),*[Path(r["observation"]) for r in extras]]
            anchors=[*middle["anchors"],*[r["anchor"] for r in extras]]
            cap=Path(terminal["frame"])
            require_hashes({str(cap):terminal["frame_sha256"]})
            detail,ground_truth,frozen,files=assess(p,acquired["model"],early,cap,trained)
            diagnostic_pairs=[]
            for a,b in itertools.combinations([r for r in anchors if r is not None],2):
                diagnostic_pairs.append(dict(inputs=[a["path"],b["path"]],
                     no_terminal_filter=persistent([a,b],frozen,fragment=False),
                     learned_terminal=persistent([a,b],frozen),
                     exact_terminal=persistent([a,b],ground_truth)))
            verdict=dict(logger=terminal["before"],same_learned=choose_pair(anchors,frozen),
                         audited_native_late=choose_pair(anchors,ground_truth),
                         audited_native_all=choose_pair(detail["exact_label_anchors"],ground_truth),
                         pair_traces=diagnostic_pairs)
            inputs.update(fingerprints([h,fit_path,*early,cap,*files]))
            if "after_frame" in terminal:
                moved=Path(terminal["after_frame"])
                require_hashes({str(moved):terminal["after_sha256"]})
                post,post_native,post_model,_=assess(p,acquired["model"],early,moved,trained)
                verdict["recorded_adjustment"]=dict(
                    frame=post["terminal"],accepted=terminal["accepted"],reverted=terminal.get("reverted",False),
                    local_displacement_m=terminal["actual_local_m"],native_terminal=post["native_terminal"],
                    inferred_terminal=post["inferred_terminal"],
                    nominal_terminal_jaw_intercept_m=post["nominal_terminal_jaw_intercept_m"],
                    same_learned=choose_pair(anchors,post_model),
                    audited_native_late=choose_pair(anchors,post_native))
                inputs.update(fingerprints([moved]))
            rows.append(dict(tree=trial["tree"],mode=mode,stage="diagnosed",**detail,**verdict))
            print(json.dumps(dict(tree=trial["tree"],mode=mode,points=detail["native_terminal"],
                   learned=verdict["same_learned"]["valid"],native=verdict["audited_native_all"]["valid"])),flush=True)
    save(output,dict(inputs=inputs,rows=rows,scope="Offline native geometry labels used for diagnosis only, never a control input or a changed pass result."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.root,a.output)


if __name__=="__main__":
    main()
