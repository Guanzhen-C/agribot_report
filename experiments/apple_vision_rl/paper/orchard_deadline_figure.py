"""Plot observed orchard landmark ages on a common Gazebo-time axis."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .approach_capture import require_hashes
from .joint_stations import read


def draw(audit, previous, output):
    result, reference = read(audit), read(previous)
    for doc in (result,reference):
        require_hashes(doc["inputs"])
    runs = {row["condition"]:row for row in result["rows"]}
    live, delay = (runs[name] for name in ("source_clock_feedback","source_clock_with_delay"))
    if "final_vla_image" not in live.get("ages_s",{}) or not all(live["contact_pads"]) or delay["second_view_budget"]["admitted"]:
        raise ValueError("The illustrated live and delayed outcomes are not supported by the audit")
    raw = reference["post_ages_s"]
    old = dict(anchor=raw[0]-raw[1],check=reference["pre_ages_s"][0],correction=raw[0])
    new = dict(anchor=(live["anchor_stamps_ns"][1]-live["anchor_stamps_ns"][0])*1e-9,
               check=live["ages_s"]["first_terminal"][0],
               correction=live["ages_s"]["post_correction"][0],
               vote=live["ages_s"]["final_vla_image"][0])
    cutoff = 10.-delay["second_view_budget"]["available_s"]

    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10}):
        fig, ax = plt.subplots(figsize=(10,3.65),layout="constrained")
        fig.patch.set_facecolor("#ffffff")
        track = {2:old["correction"],1:new["vote"],0:cutoff}
        ax.hlines(list(track),0,list(track.values()),colors="#a2adba",linewidth=2)
        ax.axvline(10.,color="#a93b3b",linestyle=(0,(5,3)),linewidth=1.2,label="10 s limit")
        for y, record in ((2,old),(1,new)):
            ax.scatter([0.,record["anchor"]],[y,y],s=32,c="#41738a",zorder=3)
            ax.scatter(record["check"],y,s=40,color="#24766a",marker="D",zorder=3)
        ax.scatter(new["correction"],1,s=43,color="#24766a",marker="s",zorder=3)
        ax.scatter(new["vote"],1,s=53,color="#154b36",marker="D",zorder=3)
        ax.scatter(old["correction"],2,s=74,color="#a93b3b",marker="x",zorder=3)
        ax.scatter(0.,0,s=32,color="#41738a",zorder=3)
        ax.scatter(cutoff,0,s=74,color="#b16a2d",marker="x",zorder=3)
        ax.text(9.83,2.16,f'{old["correction"]:.2f} s  rejected',ha="right",color="#922e35")
        ax.annotate(f'{new["vote"]:.2f} s  final VLA image verified',xy=(new["vote"],1),xytext=(8,10),
                    textcoords="offset points",color="#154b36")
        ax.annotate(f'{cutoff:.2f} s  stopped before the second view',xy=(cutoff,0),xytext=(8,10),
                    textcoords="offset points",color="#8b4d1a")
        ax.set(xlim=(-.20,11.75), ylim=(-.36,2.57), xticks=range(0,12),
               yticks=[0,1,2],yticklabels=["Injected delay","Deadline scheduling","Prior order"],
               xlabel="Age of oldest wrist image (Gazebo seconds)",
               title="Same fruit and route, unchanged live closure criteria")
        ax.tick_params(axis="y",length=0,pad=10)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bbc2cd")
        ax.legend(loc="lower right",frameon=False)
        fig.savefig(output,dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit","previous","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    draw(a.audit,a.previous,a.output)


if __name__=="__main__":
    main()
