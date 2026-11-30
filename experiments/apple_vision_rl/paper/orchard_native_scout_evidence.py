"""Verify frozen action ranking and native custody from separate original receipts."""

import argparse
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_anchor_route_value import infer
from .orchard_fixture_feasibility import SIDES
from .orchard_matched_fixture_value import model_from
from .orchard_native_scout_choice import REVISION
from .orchard_scout_policy import choose


def verify(root,proof,out):
    protocol = root/"protocol.json"
    cfg=read(protocol)
    if cfg.get("native_revision")!=REVISION:
        raise ValueError("Use the original native shared-view trial")
    registered = read(proof)
    signed=cfg["inputs"]|registered["inputs"]|fingerprints([protocol,proof,Path(__file__)])
    require_hashes(signed)
    model = model_from(Path(cfg["weights"]["fitted_q"]))
    rows = []
    for origin in registered["rows"]:
        tag=origin["role"]
        if Path(origin["root"])!=root or tag not in SIDES:
            raise ValueError("Native evidence must address the same registered assignments")
        d=root/tag
        events=read(d/"harvest.json")["events"]
        warm=unique(events,"native_scout_admission")
        vote=unique(events,"native_scout_choice")
        p=dict(fixture=tag,admitted=warm["admitted"] if warm else [],
               sampled_view=None,chosen_side=None,native=origin)
        if vote is not None:
            image = vote["inputs"]
            plan=vote["choices"]
            guess={k:infer(model,r["features"]) for k,r in plan.items()}
            result=choose(plan,"fitted_q",dict(fitted_q=model))
            if (not warm or sorted(plan)!=sorted(warm["admitted"]) or set(guess)!=set(vote["scores"]) or
                    any(abs(guess[k]-vote["scores"][k])>1e-6 for k in guess) or result!=vote["side"] or
                    image not in signed or Path(image)!=d/"anchor_0.npz"):
                raise ValueError("Actual choice does not agree with the frozen scoring or original observation")
            p.update(sampled_view=image,chosen_side=result,replayed_scores=guess,available_both=set(plan)==set(SIDES),
                     opposite_of_blocked=result is not None and result!=tag)
            confirm=unique(events,"native_scout_confirm_decision")
            if confirm:
                p["confirm"] = confirm
                if confirm["side"]!=result or confirm["sim_time"]<vote["sim_time"]:
                    raise ValueError("The observed side and confirmation do not follow the original choice")
            if origin["stationary_complete"] and (not confirm or not confirm["agreement"] or confirm["value"]<=0.):
                raise ValueError("Native custody does not follow the admitted fresh sensor pair")
        elif origin["closure_issued"]:
            raise ValueError("Unexpected closure without the registered learned action")
        rows.append(p)
    if {r["fixture"] for r in rows}!=set(SIDES):
        raise ValueError("Every registered fixture profile must appear in the audit")
    save(out,dict(inputs=signed,rows=rows,scope="Recompute frozen scores from the logged causal descriptors and "
         "verify native custody separately. This does not estimate behavior outside the stationary simulator."))
    print(json.dumps([{k:r.get(k) for k in ("fixture","admitted","chosen_side","opposite_of_blocked")}|
                      dict(complete=r["native"]["stationary_complete"],pads=r["native"]["bilateral"]) for r in rows]),
          flush=True)


def figure(source,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doc=read(source)
    sig=doc["inputs"]|fingerprints([source,Path(__file__)])
    require_hashes(sig)
    if out.exists() or out.with_suffix(".json").exists() or any(not r["native"]["stationary_complete"] for r in doc["rows"]):
        raise ValueError("This figure requires two verified native completions")
    fig,ax=plt.subplots(2,3,figsize=(10.2,7.3),layout="constrained",facecolor="#f7f8f6")
    fig.suptitle("A shared wrist look drives two different native choices",fontsize=17,fontweight="bold",color="#273637")
    ordered=sorted(doc["rows"],key=lambda r:SIDES.index(r["fixture"]))
    for i,r in enumerate(ordered):
        role="A" if r["chosen_side"]=="aimed_minus" else "B"
        blocked="A" if r["fixture"]=="aimed_minus" else "B"
        f=list(r["native"]["route"]["frames"])
        for col,(path,title) in enumerate(zip(f,("Shared wrist exposure","Selected second anchor","Verified terminal"),
                                                strict=True)):
            with np.load(path,allow_pickle=False) as a:
                ax[i,col].imshow(a["wrist_rgb"][50:438,100:541])
            ax[i,col].set_axis_off()
            if not i:
                ax[i,col].set_title(title,fontsize=12,fontweight="bold")
        text=(f"Twig blocks side {blocked}",f"Frozen model chose side {role}",
              f"Two-pad grasp, fruit in tray")
        for col,t in enumerate(text):
            ax[i,col].text(.029,.055,t,transform=ax[i,col].transAxes,color="white",fontsize=9,
                          bbox=dict(facecolor="#805133" if col==0 else "#086859",edgecolor="none",pad=5))
    fig.supxlabel("Actual stationary Gazebo runs. The vehicle did not drive.",fontsize=10,color="#31423a")
    fig.savefig(out,dpi=174)
    plt.close(fig)
    save(out.with_suffix(".json"),dict(inputs=sig|fingerprints([out]),native_conditions=ordered))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("command",choices=("verify","figure"))
    for k in ("root","proof","source","output"):
        arg.add_argument("--"+k,required=k=="output",type=lambda s:Path(s).resolve())
    a=arg.parse_args()
    if a.command=="verify":
        verify(a.root,a.proof,a.output)
    else:
        figure(a.source,a.output)
