"""Render enrolled, exposed and actionable contexts plus their actual camera data."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_pose_conditioned_capture import MENU
from .orchard_pose_conditioned_evidence import FOLDS, VERIFIED
from .orchard_phase_legacy_replay import legacy


LABEL = {
    "stay":"Stay", "retreat":"Axial retreat",
    "oblique_minus":"Left / fixed", "oblique_plus":"Right / fixed",
    "aimed_minus":"Left / aim", "aimed_plus":"Right / aim",
}


def orientation_effect(rows, seed=49):
    by_tree = defaultdict(list)
    for row in rows:
        y = row["outcomes"]
        for side in ("minus","plus"):
            a,b = "oblique_"+side,"aimed_"+side
            if a in y and b in y:
                by_tree[row["tree"]].append(int(y[b])-int(y[a]))
    per_tree = {t:dict(n=len(v),delta=float(np.mean(v))) for t,v in sorted(by_tree.items())}
    effects = np.asarray([v["delta"] for v in per_tree.values()])
    interval = None
    if len(effects)>=4:
        rng = np.random.default_rng(seed)
        mc = effects[rng.integers(len(effects),size=(5000,len(effects)))].mean(1)
        interval = np.quantile(mc,[.025,.975]).tolist()
    return dict(paired=sum(v["n"] for v in per_tree.values()),trees=len(effects),per_tree=per_tree,
                tree_weighted_delta=float(effects.mean()) if len(effects) else None,
                descriptive_tree_bootstrap_interval=interval)


def original_mask(rows):
    records, counts = [], Counter()
    for row in rows:
        if not row["trigger"]:
            continue
        if "stay" not in row["options"]:
            counts["same_pose_unmeasured"] += 1
            continue
        baseline = legacy(row)
        counts[(baseline["action"] or "no_action") if baseline["retried"] else "trigger_not_supported"] += 1
        records.append(dict(tree=row["tree"],trigger=row["trigger"],record=row["record"],decision=baseline))
    return dict(counts=counts,records=records,
                scope="Original legal-subset vote replay on recorded same-pose frames; no action executed.")


def flows(doc, path):
    import matplotlib.pyplot as plt

    fig,(a,b) = plt.subplots(1,2,figsize=(10.8,4.),layout="constrained",gridspec_kw=dict(width_ratios=[1.05,1.]))
    x = np.arange(len(FOLDS))
    series = [("enrolled_contexts","Registered","#d7dfe4"),("first_observed","Exposure","#9aaebc"),
              ("triggered","Phase veto","#b46149"),("full_menu_measured","All six measurable","#35767b")]
    for j,(metric,label,col) in enumerate(series):
        values = [doc["stats"][f][metric] for f in FOLDS]
        bars = a.bar(x+(j-1.5)*.19,values,width=.175,label=label,color=col)
        a.bar_label(bars,fontsize=8,padding=2)
    a.set(xticks=x,xticklabels=["Train","Calibration","Held-out"],ylabel="Pregrasp contexts",
          ylim=(0,1.2*max(s["enrolled_contexts"] for s in doc["stats"].values())+2))
    a.set_title("Scope and attrition",loc="left",weight="bold")
    a.legend(fontsize=8,frameon=False,ncol=2)
    test = doc["stats"]["test"]["per_option"]
    x = np.arange(len(MENU))
    m = [test[q]["measured"] for q in MENU]
    yes = [test[q]["accepted"] for q in MENU]
    b.barh(x,m,color="#d9e1e5",label="Measured within budget")
    b.barh(x,yes,color="#35767b",label="Two legal ADVANCE votes")
    for y,(n,c) in enumerate(zip(m,yes)):
        b.text(n+.10,y,f"{c}/{n}",va="center",fontsize=8,color="#25383d")
    b.set(yticks=x,yticklabels=[LABEL[k] for k in MENU],xlabel="Held-out observations",
          xlim=(0,max(m)+2))
    b.invert_yaxis()
    b.set_title("Original VLA response to one view",loc="left",weight="bold")
    b.legend(loc="upper left",bbox_to_anchor=(0,-.17),ncol=2,fontsize=8,frameon=False)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(path,dpi=175)
    plt.close(fig)


def cameras(row, path):
    import matplotlib.pyplot as plt

    from vla_wire import CROP
    opt = row["options"]
    m = "aimed_plus"
    items = [("Initial",row["initial"],[row["first"]])]
    items.extend((LABEL[k],opt[k]["views"][0],opt[k]["votes"]) for k in ("stay","retreat","oblique_plus",m))
    items.append(("Canonical return",opt[m]["returned"],[]))
    fig, axes = plt.subplots(2,3,figsize=(9.5,6.),layout="constrained")
    for ax,(label,raw,votes) in zip(axes.flat,items,strict=True):
        with np.load(raw["path"],allow_pickle=False) as frame:
            ax.imshow(frame["wrist_rgb"][CROP])
        ax.set_title(label,weight="bold",fontsize=11)
        text = " / ".join(f"{v['action']} {v['margin']:.3f}" for v in votes) or "Fresh frame; not scored"
        legal = len(votes)==2 and all(v["action"]=="ADVANCE" and v["accepted"] for v in votes)
        ax.set_xlabel(text,fontsize=8,color="#236661" if legal else "#373638")
        ax.set_xticks([])
        ax.set_yticks([])
        for line in ax.spines.values():
            line.set_color("#236661" if legal else "#acb7c0")
    fig.suptitle(f"Registered held-out tree {row['tree']} | {1000*row['context']['advance_m']:.0f} mm approach perturbation",
                 weight="bold",fontsize=13)
    fig.savefig(path,dpi=175)
    plt.close(fig)


def report(verified, out):
    doc = read(verified)
    if doc["schema"]!=VERIFIED:
        raise ValueError("Figures need independently audited observations")
    require_hashes(doc["inputs"])
    paths = [out/"cohort_and_approval.png"]
    flows(doc,paths[0])
    # Pick the first enrolled held-out tree with a complete match; prefer its unshifted context.
    test = [k["tree"] for k in doc["jobs"] if k["fold"]=="test"]
    full = [r for r in doc["rows"] if r["fold"]=="test" and len(r["outcomes"])==len(MENU)]
    row = min(full,key=lambda r:(test.index(r["tree"]),r["context"]["advance_m"])) if full else None
    examples = {}
    if row:
        paths.append(out/"heldout_actual_wrist_views.png")
        cameras(row,paths[-1])
        examples["matched"] = row["record"]
        paired = [r for r in full if r["tree"]==row["tree"] and
                  r["context"]["index"]!=row["context"]["index"]]
        if paired:
            shifted = max(paired,key=lambda r:r["context"]["advance_m"])
            paths.append(out/"heldout_same_tree_shifted_wrist_views.png")
            cameras(shifted,paths[-1])
            examples["same_tree_shifted"] = shifted["record"]
    groups = {f:orientation_effect([r for r in doc["rows"] if r["fold"]==f]) for f in FOLDS}
    control = {f:original_mask([r for r in doc["rows"] if r["fold"]==f]) for f in FOLDS}
    save(out/"figure_sources.json",dict(inputs=fingerprints([verified,Path(__file__),*paths,
             Path(__file__).with_name("orchard_phase_legacy_replay.py"),
             Path(__file__).with_name("pregrasp_retry.py")]),effect=groups,legacy=control,
        examples=examples,scope="Descriptive paired orientation contrast; not task success."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("verified","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    report(a.verified,a.output)
