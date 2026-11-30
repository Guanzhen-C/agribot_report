"""Plot real first-anchor images and outcomes for the crossed twig contrast."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import OBSERVED
from .orchard_fixture_feasibility import SIDES
from .orchard_matched_fixture_audit import AUDIT
from .orchard_matched_fixture_capture import PROFILES


def render(audit, tree, out):
    data = read(audit)
    if data["schema"]!=AUDIT or out.exists() or out.with_suffix(".json").exists():
        raise ValueError("Use a verified optical cohort and a new report path")
    signed = data["inputs"]|fingerprints([audit,Path(__file__)])
    require_hashes(signed)
    case, = [r for r in data["cases"] if r["tree"]==tree]
    checks = case["conditions"]
    if any(checks[p]["options"][s]["status"]!=OBSERVED for p in PROFILES for s in SIDES):
        raise ValueError("All six genuine matched view exposures are required for this figure")
    names = ["Unmodified tree","Twig at view A","Twig at view B"]
    fig, axs = plt.subplots(2,3,figsize=(9.8,6.8),layout="constrained",facecolor="#f6f6f1")
    fig.suptitle("A twig changes which wrist view is useful",fontsize=17,fontweight="bold",color="#242e2e")
    for col,(profile,name) in enumerate(zip(PROFILES,names,strict=True)):
        case = checks[profile]
        for row,role in enumerate(SIDES):
            panel = axs[row,col]
            o = case["options"][role]
            img = Path(o["frames"]["first"]["path"])
            with np.load(img,allow_pickle=False) as a:
                panel.imshow(a["wrist_rgb"][80:426,147:493])
            panel.set_axis_off()
            if not row:
                panel.set_title(name,fontweight="bold")
            paired = o.get("paired_depth",{}).get("first")
            n = paired["retained_stem_rays"] if paired else o["depth_support"][0]
            total = paired["baseline_stem_rays"] if paired else n
            ok = o["useful"]
            banner = f"{'View A' if row==0 else 'View B'}  |  {n}/{total} stem rays"
            panel.text(.02,.04,banner,transform=panel.transAxes,fontsize=10,color="white",
                       bbox=dict(facecolor="#076c60" if ok else "#a24139",edgecolor="none",pad=4))
    fig.supxlabel("Green: independent stem pair and lateral accuracy verified  |  Red: evidence insufficient",
                  fontsize=10,color="#35403f")
    fig.savefig(out,dpi=174)
    plt.close(fig)
    save(out.with_suffix(".json"),dict(tree=tree,conditions=checks,inputs=signed|fingerprints([out]),
         scope="Genuine Gazebo wrist crops after checked moving segments. Ray counts are sampled directions; "
               "the result is optical and the fingers never close."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit","output"):
        p.add_argument("--"+name,required=True,type=lambda p:Path(p).resolve())
    p.add_argument("--tree",required=True,type=int)
    q = p.parse_args()
    render(q.audit,q.tree,q.output)
