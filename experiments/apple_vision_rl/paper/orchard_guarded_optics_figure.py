"""Render the actual wrist images along the diagnosed re-occlusion sequence."""

import argparse
from pathlib import Path

import numpy as np

from vla_wire import CROP
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


COLUMNS = (("initial","Initial veto"), ("_guarded_view_0","Checked side view"),
           ("_guarded_canonical","Canonical return"), ("_forecast_canonical_mid","Open +26 mm"),
           ("_deadline_canonical_0","Original first landmark"))


def render(source,out):
    import matplotlib.pyplot as plt

    d = read(source)
    require_hashes(d["inputs"])
    cases = {row["job"]:{r["phase"]:r for r in row["optical_stages"]} for row in d["cases"]}
    roles = (("minus_geometry","Geometric view choice"),("minus_learned","Learned view choice"))
    fig,axs = plt.subplots(2,5,figsize=(14.3,6.6),layout="constrained")
    sources = []
    for i,(role,caption) in enumerate(roles):
        for j,(phase,title) in enumerate(COLUMNS):
            ax = axs[i,j]
            r = cases[role][phase]
            raw = r["raw"]
            with np.load(raw,allow_pickle=False) as f:
                ax.imshow(f["wrist_rgb"][CROP])
            detected = "axis estimated" if r["predicted_axis"] is not None else "no axis estimate"
            ax.set_xlabel(f"{r['physically_observed_stem_rays']} stem rays in depth\n"
                          f"{r['observed_fixture']}/{r['crop_rays']} blocked by twig\n{detected}",fontsize=8)
            if i==0:
                ax.set_title(title,fontsize=11,weight="bold")
            if j==0:
                ax.set_ylabel(caption,fontsize=10,weight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            sources.append(dict(role=role,phase=phase,path=raw))
    fig.suptitle("Mobile branch recovery: original landmark movement re-occludes the stem",
                 fontsize=14,weight="bold")
    fig.savefig(out,dpi=165,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)
    save(out.with_suffix(".json"),dict(sources=sources,inputs=fingerprints([Path(__file__),source,out,
         *(p["path"] for p in sources)]),scope="Original Gazebo wrist camera crops; labels are post-run measurements."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","output"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    render(a.source,a.output)
