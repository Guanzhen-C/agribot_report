"""Plot ground-support preview and the measured straight-route terminations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read
from .orchard_support_departure import HIGH_WARP_RAD, LOW_WARP_RAD, speed_at


def draw(profile, audit, output):
    plan,evidence = read(profile),read(audit)
    require_hashes(plan["inputs"]|evidence["inputs"])
    shape = plan["geometry"]
    rows = {r["method"]:r for r in evidence["rows"]}
    length = plan["edge"]["arc_length_m"]
    x = [r["along_m"] for r in shape]
    warp = np.rad2deg([r["warp_bound_rad"] for r in shape])
    from matplotlib.ticker import MultipleLocator

    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10}):
        fig,(top,bottom) = plt.subplots(2,1,figsize=(10,5.55),sharex=True,
                                       gridspec_kw=dict(height_ratios=[2.1,1]),layout="constrained")
        top.plot(x,warp,color="#186a72",linewidth=2,label="Four-wheel support mismatch")
        top.axhspan(np.rad2deg(LOW_WARP_RAD),np.rad2deg(HIGH_WARP_RAD),color="#d9e8e7",alpha=.75,
                    label="Preview speed interpolation")
        top.set(ylabel="Planned support warp (deg)",ylim=(0,5.8),title="The original orchard exit: support preview and native runs")
        top.legend(loc="upper right",frameon=False)
        twin = top.twinx()
        twin.plot(x,[speed_at(shape,t)[0] for t in x],color="#826d37",linewidth=1.1,ls=(0,(4,2)))
        twin.set(ylabel="Preview speed cap (m/s)",ylim=(.04,.125))

        labels = (("nominal","Original speed","#a7514b"),("fixed","Fixed low speed","#786836"),
                  ("preview","Terrain preview","#285d72"))
        for i,(key,display,color) in enumerate(labels):
            native = rows[key]["egress"]
            advance = native["progress_m"]
            if advance is None:
                continue
            bottom.hlines(i,0.,length,color="#d5dce0",linewidth=1.8)
            bottom.hlines(i,0.,advance,color=color,linewidth=2.2)
            bottom.scatter(advance,i,s=64,marker="x",color=color,zorder=3)
            bottom.text(advance+.027,i+.14,f"{advance:.2f} m",color=color,va="center")
        bottom.set(xlim=(-.045,1.72),ylim=(-.38,2.54),yticks=range(3),yticklabels=[x[1] for x in labels],
                   xlabel="Distance along the original forward arc (m)")
        bottom.xaxis.set_major_locator(MultipleLocator(.2))
        bottom.axvline(length,color="#9eaaaf",ls=":",lw=1)
        for ax in (top,bottom,twin):
            ax.spines[["top","right"]].set_visible(False)
        bottom.spines["left"].set_visible(False)
        bottom.tick_params(axis="y",length=0,pad=8)
        fig.savefig(output,dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("profile","audit","output"):
        p.add_argument("--"+key,type=Path,required=True)
    opts = p.parse_args()
    draw(opts.profile,opts.audit,opts.output)


if __name__=="__main__":
    main()
