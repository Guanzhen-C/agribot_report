"""Retain the screened denominator and compare measured decisions by tree."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_phase_transfer import SCHEMA


POLICIES = ("stay","retreat","scores_only","scores_rgbd","observed_oracle")


def key(r):
    return r["tree"],r["context"]["index"]


def matched_effect(rows,treatment,metric):
    grouped = {}
    for r in rows:
        treated,control = (r["results"][a][metric] for a in (treatment,"retreat"))
        grouped.setdefault(r["tree"],[]).append(float(treated)-float(control))
    means = [float(np.mean(grouped[k])) for k in sorted(grouped)]
    interval = None
    if len(means) >= 2:
        # Resample independent trees, not multiple offsets from a single park.
        rng = np.random.default_rng(2026112146)
        draws = rng.choice(means,size=(6000,len(means)),replace=True).mean(axis=1)
        interval = np.quantile(draws,[.025,.975]).tolist()
    return dict(trees=len(means),tree_mean=float(np.mean(means)) if means else None,
                tree_resample_range95=interval,values_by_tree=dict(zip(sorted(grouped),means,strict=True)))


def summarize(root,output):
    files = [root/"protocol.json",root/"scored/scores.json",root/"transfer.json",root/"legacy_replay.json"]
    protocol, bank, new, old = map(read,files)
    if protocol["study"] != SCHEMA or bank["folds"] != protocol["partitions"]:
        raise ValueError("Require the original predeclared transfer roster")
    if (str(files[1]) not in new["inputs"] or str(files[1]) not in old["inputs"] or
            len({r["tree"] for r in protocol["jobs"]}) != len(protocol["jobs"])):
        raise ValueError("Comparisons must use identical measured frames and distinct trees")
    inputs = fingerprints([Path(__file__),*files])
    for src in (protocol,bank,new,old):
        inputs |= src["inputs"]
    require_hashes(inputs)
    rows = new["eligible_rows"]
    baseline = {key(r):r for r in old["cases"]}
    if len(rows) != len(baseline) or {key(r) for r in rows} != set(baseline):
        raise ValueError("The legacy and reobservation controls do not have paired exposure counts")
    matched = []
    for r in rows:
        b = baseline[key(r)]
        if b["reason"] != r["phase_reason"] or r["initial"] != b["initial"]:
            raise ValueError("Both controls must see the same original phase error")
        matched.append(r|dict(legacy=b["legacy"]))
    states = []
    for job in protocol["jobs"]:
        receipt = root/"attempts"/(job["id"]+".json")
        data = read(receipt)
        if data["job"] != job:
            raise ValueError("The denominator changed after the frozen actor ran")
        inputs |= fingerprints([receipt])|data["inputs"]
        counts = data["status"]
        full = [r for r in bank["rows"] if r["tree"] == job["tree"]]
        uncertain = [r for r in matched if r["tree"] == job["tree"]]
        if counts.get("captured",0) != len(full):
            raise ValueError("A captured pair was dropped before the comparison")
        states.append(dict(tree=job["tree"],planned=len(job["contexts"]),reached=len(data["records"]),
                           pairs=len(full),eligible=len(uncertain),error=data["error"]))
    policies = dict(new["endpoints"]["all_eligible"])
    n = len(matched)
    if n:
        policies["legacy"] = dict(admissible=sum(r["legacy"]["action"]=="ADVANCE" for r in matched),
            any_legal=sum(r["legacy"]["action"] is not None for r in matched),cases=n,
            trees=len({r["tree"] for r in matched}))
    else:
        policies["legacy"] = dict(admissible=0,any_legal=0,cases=0,trees=0)
    effects = {name:{measure:matched_effect(matched,name,measure) for measure in ("legal","utility","time_s")}
               for name in ("scores_only","scores_rgbd")}
    rejects = Counter()
    for r in matched:
        if r["results"]["retreat"]["legal"] and not r["results"]["scores_rgbd"]["legal"]:
            rejects["value_abstained" if r["results"]["scores_rgbd"]["action"]=="stop"
                    else "different_view"] += 1
    p = dict(inputs=inputs,cohort=states,policies=policies,eligible=n,effects_vs_fixed_retreat=effects,
             rgbd_missed_fixed_approvals=rejects,scope="Measured pairs with a matching view reset; report "
             "approvals, not contact or grasp rates. Descriptive within-sample tree resampling is not proof "
             "of population uncertainty on such a small conditional sample.")
    save(output,p)
    print(json.dumps(dict(trees=len(states),planned=sum(x["planned"] for x in states),
        paired=sum(x["pairs"] for x in states),eligible=n,misses=rejects)),flush=True)


def draw(report,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    d=read(report)
    require_hashes(d["inputs"])
    rows=d["cohort"]
    fig,(l,r)=plt.subplots(1,2,figsize=(11,5.4),layout="constrained",gridspec_kw={"width_ratios":[1.,1.]})
    names=[str(row["tree"]) for row in rows]
    pairs=[row["pairs"] for row in rows]
    gaps=[row["planned"]-row["pairs"] for row in rows]
    l.barh(names,pairs,color="#20756b",label="Paired observations")
    l.barh(names,gaps,left=pairs,color="#dbe1e6",label="Missing or rejected")
    l.set_title("A  Every enrolled tree",loc="left",weight="bold")
    l.invert_yaxis()
    l.xaxis.set_major_locator(MaxNLocator(integer=True))
    l.set_xlabel("Registered observation contexts")
    l.set_ylabel("Original orchard tree ID")
    l.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
    group = ("legacy",*POLICIES)
    titles = ("Legacy legal mask","Same pose","Fixed retreat","Score-only","RGB-D value","Observed oracle")
    counts = [d["policies"][v].get("admissible",0) for v in group]
    b=r.barh(titles,counts,color=["#567c83","#20756b","#20756b","#b36149","#b36149","#77828e"])
    r.bar_label(b,fmt="%d",padding=5)
    r.invert_yaxis()
    r.xaxis.set_major_locator(MaxNLocator(integer=True))
    r.set_xlim(0,max(1,max(counts)*1.28))
    r.set_title(f"B  {d['eligible']} qualifying phase-error contexts",loc="left",weight="bold")
    r.set_xlabel("Forward authorizations on recorded view pairs")
    for ax in (l,r):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Frozen observation policy on independent orchard trees",weight="bold",color="#223047")
    fig.savefig(out,dpi=185)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--output",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--figure",type=lambda s:Path(s).resolve())
    a=p.parse_args()
    summarize(a.root,a.output)
    if a.figure:
        draw(a.output,a.figure)
