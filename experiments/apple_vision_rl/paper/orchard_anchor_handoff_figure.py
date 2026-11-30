"""Plot a native matched-view pair using the original wrist exposures and task events."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_anchor_route_bank import T_SIM_NS
from .stem_match_plan import comparable, pose_gap


ROLES = ("forward","aimed_minus")
NAMES = ("Straight","Aimed side")
COLORS = ("#9b4038","#06655e")


def load_pair(verified, root):
    audit = read(verified)
    selected = {r["role"]:r for r in audit["rows"] if Path(r["root"])==root}
    if set(selected)!=set(ROLES) or any(r["shutter_count"]!=3 for r in selected.values()):
        raise ValueError("A behavior pair must have both original measured three-view routes")
    signed = audit["inputs"]|fingerprints([verified,Path(__file__)])
    require_hashes(signed)
    plan = read(root/"protocol.json")
    items = []
    for role in ROLES:
        result = selected[role]
        events = read(root/role/"harvest.json")["events"]
        route = unique(events,"native_anchor_route_measured",role=role)
        vote = unique(events,"task_policy_step",action="ADVANCE",accepted=True)
        terminal = Path(route["frames"][-1])
        match = unique(events,"native_anchor_gate",frame=str(terminal))
        if result["route"]!=route or not 0.<route["elapsed_s"]<=T_SIM_NS*1e-9 or not vote or not match:
            raise ValueError("The route or its optical receipt is missing from the native sequence")
        images,poses,stamps = [],[],[]
        for path in map(Path,route["frames"]):
            if str(path) not in signed or path.parent!=root/role:
                raise ValueError("Use only fingerprinted original views from the registered run")
            with np.load(path,allow_pickle=False) as npz:
                images.append(npz["wrist_rgb"][60:440,152:488])
                t,d,j = [int(npz[name]) for name in ("wrist_rgb_ns","depth_ns","joint_ns")]
                if t<=0 or abs(t-d)>65_000_000 or not 0<=d-j<=110_000_000:
                    raise ValueError("Image and measured joints are not contemporaneous")
                poses.append((npz["tcp_in_base"].tolist(),npz["base_in_world"].tolist()))
                stamps.append(d)
        if not 0<stamps[0]<stamps[1]<stamps[2] or not comparable(*poses[-1],plan["expected"]["terminal"],
                                                                plan["expected"]["base"]):
            raise ValueError("Original exposures do not corroborate the matched terminal pose")
        close = unique(events,"native_anchor_ramp_issued")
        if bool(close)!=result["closure_issued"] or (close and (not match["passed"] or close["age_s"]>10.)):
            raise ValueError("Native closure does not follow the recorded optical verdict")
        items.append(dict(result=result,images=images,terminal=poses[-1][0],stamps=stamps,match=match,
                          timeline=[(vote["sim_time"],"Advance"),(stamps[-1]*1e-9,"Last view")]+
                                    [(e["sim_time"],name) for en,name in (
                                        ("stem_contacts_confirmed","Two-pad contact"),
                                        ("fruit_deposited","Deposit"),("vla_task_completed","Stowed / finished"))
                                     if (e:=unique(events,en)) is not None]))
    return items,signed


def render(verified,root,out):
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    items,signed = load_pair(verified,root)
    fig = plt.figure(figsize=(10.5,9.2),layout="constrained",facecolor="#f5f6f4")
    grids = fig.add_gridspec(3,3,height_ratios=(1.,1.,.43))
    fig.suptitle("Matched grasp geometry, different wrist evidence",fontsize=18,fontweight="bold",
                 color="#1c292b")
    for i,row in enumerate(items):
        reading = row["match"]["estimate"]
        for j,img in enumerate(row["images"]):
            ax = fig.add_subplot(grids[i,j])
            ax.imshow(img)
            ax.set_axis_off()
            if i==0:
                ax.set_title(("First anchor","Second anchor","Matched terminal")[j],loc="left",fontweight="bold")
            if j in (0,2):
                verdict = ("No supported pair" if not reading["valid"] else
                           f'Optical offset {reading["offset_m"]*1000:+.3f} mm')
                ax.text(.025,.045,NAMES[i] if j==0 else verdict,transform=ax.transAxes,color="white",
                        fontsize=9,fontweight="bold",bbox=dict(facecolor=COLORS[i],edgecolor="none",pad=4))
    ax = fig.add_subplot(grids[2,:])
    ax.set_facecolor("#fff")
    for i,row in enumerate(items):
        y = 1-i
        values,names = zip(*row["timeline"],strict=True)
        ax.plot(values,[y]*len(values),"-o",color=COLORS[i])
        for k,(t,label) in enumerate(zip(values,names,strict=True)):
            ax.annotate(label,(t,y),xytext=(0,10 if k%2==0 else -14),textcoords="offset points",
                        ha="center",va="center",fontsize=9,color="#263c3e")
    ax.set_yticks([0,1],labels=NAMES[::-1])
    ax.set_ylim(-.5,1.5)
    ax.set_xlabel("Gazebo time since independent start (s)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="x",alpha=.22)
    fig.savefig(out,dpi=175)
    plt.close(fig)
    diff, angle = pose_gap(*(r["terminal"] for r in items))
    save(out.with_suffix(".json"),dict(inputs=signed|fingerprints([out]),root=str(root),
         terminal_gap_mm=diff*1000,terminal_gap_rad=angle,
         rows=[{k:v for k,v in r.items() if k!="images"} for r in items],
         scope="Original stationary Gazebo wrist exposures and native event timeline. "
         "The optical offset is an estimate, not the true mechanical centering error."))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("verified","root","output"):
        parser.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    arg = parser.parse_args()
    render(arg.verified,arg.root,arg.output)
