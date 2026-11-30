"""Plot actual RGB frames and verify the observed depth disagreement."""

import argparse
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints,require_hashes
from .heldout_results import unique
from .joint_stations import read,save
from .wrist_view_geometry import depth_cue


def plot(root,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    path=root/"verified_parked.json"
    verified=read(path)
    require_hashes(verified["inputs"])
    r,=[r for r in verified["rows"] if r["aim_used"] and r["verified_wrist"]]
    control,=[r for r in verified["rows"] if r["variant"]=="fresh_front"]
    if control["verified_wrist"] or control["error"]!="Fresh mounted-camera depth does not support the registered user cue":
        raise ValueError("Only the verified controlled false-front comparison belongs in this figure")
    home=Path(r["directory"])
    trace=home/"harvest.json"
    events=read(trace)["events"]
    fallback=unique(events,"orchard_measured_aim_only")
    target=unique(events,"native_checked_wrist_identity")
    front=home/"whole_task/visual_target_frame.npz"
    panel=[(front,fallback["projected_pixel"],"Front camera: current depth rejected")]
    for i,name in enumerate(("witness","confirmed"),start=1):
        receipt=unique(events,"native_checked_wrist_observation",path=target[name])
        panel.append((Path(receipt["path"]),2*np.asarray(receipt["target"]["uv"]),
                      f"Wrist view {i}: matching fruit"))
    with np.load(front,allow_pickle=False) as f:
        try:
            derived=depth_cue(f["depth_m"],f["camera_in_base"],float(f["fov"]),fallback["projected_pixel"])
            mismatch=math.dist(derived,fallback["local_point"])
        except ValueError:
            mismatch=None
    if mismatch is not None and mismatch<=.045:
        raise ValueError("The runtime must not prefer its memory over support in the current image")
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.75),layout="constrained")
    for ax,(image,uv,caption) in zip(axes,panel,strict=True):
        with np.load(image,allow_pickle=False) as raw:
            ax.imshow(raw["rgb"])
        ax.add_patch(Circle(uv,21,fill=False,edgecolor="#ffc44f",linewidth=2.0))
        ax.set_title(caption,fontsize=11)
        ax.axis("off")
    fig.suptitle(f"Fixed-base optical diagnostic  |  measured wrist baseline {1000*r['actual_camera_parallax_m']:.1f} mm",
                 fontsize=13)
    fig.savefig(out,dpi=160,facecolor="white")
    plt.close(fig)
    save(out.with_suffix(".json"),dict(inputs=fingerprints([path,trace,Path(__file__),*(q[0] for q in panel),out]),
         sampled_current_to_remembered_m=mismatch,wrist_parallax_m=r["actual_camera_parallax_m"],
         reference_gate_m=.045,full_parked_task=r["full_parked_task"],scope="Original Gazebo camera images; circles mark the "
         "rejected front cue and the two actual wrist detections. No grasp success implied."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    plot(a.root,a.output)
