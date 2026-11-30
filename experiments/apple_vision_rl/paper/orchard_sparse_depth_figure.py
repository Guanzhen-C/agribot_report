"""Report the measured depth coverage, offline ablation and exposed mobile replay."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from vla_wire import DEPTH_ROI
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_sparse_depth_fit import SPLITS, near


PALETTES = ("#385D76", "#718E9C", "#CB7648", "#316B53")
MODES = ("frozen", "spatial_repair", "matched_flow", "paired_flow")
LABELS = ("Original", "Pinhole repair", "Matched flow", "Paired flow")


def topology(a, b):
    """Classify native depth turnover by the occupied neighbourhood on both frames."""
    ma, mb = near(a), near(b)
    inside = ma[1:-1,1:-1] != mb[1:-1,1:-1]
    ys, xs = np.nonzero(inside)
    ca, cb = [sliding_window_view(m, (3,3))[ys,xs].sum(axis=(1,2))-m[ys+1,xs+1] for m in (ma,mb)]
    edge = ((0 < ca) & (ca < 8)) | ((0 < cb) & (cb < 8))
    total = int(np.count_nonzero(ma != mb))
    return dict(near_cells=[int(ma.sum()),int(mb.sum())], changes=total,
                contour_changes=int(edge.sum()), interior_changes=int(np.count_nonzero((ca == 8) & (cb == 8))),
                isolated_changes=int(np.count_nonzero((ca == 0) & (cb == 0))), roi_rim_changes=total-len(ys))


def depth(path):
    with np.load(path, allow_pickle=False) as f:
        return f["wrist_depth_m"][DEPTH_ROI]


def profile(plan, replay):
    distribution = {}
    for fold in SPLITS:
        rows = [topology(*(depth(item["path"]) for item in row["shots"])) for row in plan["rows"] if row["fold"] == fold]
        support = [n for row in rows for n in row["near_cells"]]
        changes = Counter()
        for row in rows:
            changes.update({k:v for k,v in row.items() if k != "near_cells"})
        distribution[fold] = dict(count=len(rows), min_near=min(support), median_near=float(np.median(support)),
                                  max_near=max(support), cell_counts=dict(changes))
    for ident, data in replay["modes"]["frozen"].items():
        cells = [depth(q["raw"]) for q in data["exposures"]]
        distribution[ident] = dict(first_near=int(near(cells[0]).sum()),
                                   changes=[topology(a,b) for a,b in zip(cells,cells[1:])])
    return distribution


def draw(root):
    paths = [root/q for q in ("plan.json", "comparison.json", "development_replay.json")]
    plan, cmp, replay = map(read, paths)
    signed = cmp["inputs"] | replay["inputs"] | fingerprints([Path(__file__), *paths])
    require_hashes(signed)
    distribution = profile(plan, replay)
    fig, (a, b, c) = plt.subplots(1,3,figsize=(12.7,4.35), gridspec_kw=dict(width_ratios=[1.35,1,1]))
    fig.subplots_adjust(left=.117,right=.976,top=.77,bottom=.233,wspace=.38)
    methods = [cmp["results"][m]["test"]["measured"] for m in MODES]
    y = np.arange(len(MODES))
    a.barh(y-.14,[m["correct_pair"] for m in methods],height=.22,color=PALETTES,zorder=3)
    a.barh(y+.14,[m["false_advance"] for m in methods],height=.22,color="none",edgecolor=PALETTES,hatch="///",zorder=3)
    for i,m in enumerate(methods):
        a.text(m["correct_pair"]+.8,i-.14,str(m["correct_pair"]),va="center",fontsize=9)
        a.text(m["false_advance"]+.8,i+.14,str(m["false_advance"]),va="center",fontsize=9)
    a.set(yticks=y,yticklabels=LABELS,ylim=(3.6,-.6),xlim=(0,58),xlabel="Pairs (58 total, 13 trees)",
          title="A  Measured observation pairs")
    a.grid(axis="x",color="#e2e7ea",zorder=0)
    for chart, kind, title in ((b,"learned_optical_calibrated","B  Mobile failure replay"),
                               (c,"calibrated_cylinder","C  Successful mobile run replay")):
        for mode,color,style in zip((MODES[0],*MODES[2:]),(PALETTES[0],*PALETTES[2:]),("-","--","-.",),strict=True):
            r, = [v for key,v in replay["modes"][mode].items() if key.endswith("_"+kind)]
            logits = [p["signed_advance_margin"] for p in r["exposures"]]
            chart.plot(np.arange(len(logits))+1,logits,color=color,linestyle=style,marker="o",markersize=4,
                        linewidth=1.45,label=LABELS[MODES.index(mode)])
        chart.axhline(.12,color="#666971",linestyle=":",label="Original 0.12 gate",linewidth=1.2)
        chart.grid(axis="y",color="#e2e7ea",zorder=0)
        chart.set(ylim=(-.36,.325), xticks=np.arange(len(logits))+1,xlabel="Actual new camera frame",title=title)
    b.set_ylabel("Signed ADVANCE margin",labelpad=2)
    c.legend(loc="lower right", fontsize=7.75, frameon=False, handlelength=2.1)
    fig.suptitle("Pregrasp adaptation improves the paired bank but fails the mobile replay",
                 y=.94,fontsize=15,fontweight="semibold")
    fig.text(.117,.076,"A: filled = correct accepted pair; hatched = incorrectly accepted ADVANCE. "
             "B/C: current-frame repair exactly overlaps the original.",fontsize=9)
    fig.text(.117,.038,"Training used the same 24 measured pairs from 8 trees. Mobile traces are diagnostic replay, not executed policies.",fontsize=9)
    output = root/"pregrasp_transfer.png"
    fig.savefig(output,dpi=200)
    plt.close(fig)
    save(root/"depth_coverage.json", dict(inputs=signed|fingerprints([output]), rows=distribution,
         scope="Counts are pixels, not independent samples. An edge transition has at least one and fewer than eight "
               "near-depth neighbours in at least one exposure. These are not measured contact outcomes."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=lambda value: Path(value).resolve())
    draw(p.parse_args().root)
