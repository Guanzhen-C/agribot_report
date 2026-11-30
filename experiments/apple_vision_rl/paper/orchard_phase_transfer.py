"""Measure transfer of the frozen active view decision on a distinct native tree bank."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_phase_gate import MAX_SIM_NS, RESTORED_FRAME_S, select, timing_reserve, trigger
from .orchard_pregrasp_fit import LEARNERS, result, stats
from .orchard_pregrasp_pairs import CHOICES, SCHEMA as CAPTURE
from .orchard_pregrasp_scores import SCORED
from .orchard_pregrasp_value import ViewValue


SCHEMA = "dense-native-pregrasp-phase-transfer-v1"
SEED = 2026112145
OFFSETS_M = (-.004, -.002, 0., .002, .004)


def contexts(tree):
    offsets = sorted(OFFSETS_M, key=lambda x: digest(SEED, tree, "offset", x))
    flip = int(digest(SEED,tree,"order")[-1],16) % 2
    return [dict(index=i,jaw_offset_m=z,order=list(CHOICES[::(-1 if (i+flip)%2 else 1)]))
            for i,z in enumerate(offsets)]


def freeze(previous, fit, bank, atlases, temporal, root):
    doc = previous/"protocol.json"
    p, model, data = map(read,(doc,fit,bank))
    old = {j["tree"] for j in p["jobs"]}
    if p["schema"] != CAPTURE or data["schema"] != SCORED or str(bank) not in model["inputs"]:
        raise ValueError("Transfer cannot change the original learning samples or chosen model")
    source = Path(p["catalogue"])
    match = {r["site"]:r["tree"] for r in read(source)["sites"]}
    files = p["inputs"] | model["inputs"] | fingerprints([Path(__file__),doc,fit,bank,source])
    profiles = {}
    for atlas in atlases:
        a = read(atlas)
        reg = atlas.parent/"protocol.json"
        d = read(reg)
        if d["catalogue"] != str(source):
            raise ValueError("Park proof belongs to a different orchard")
        files |= d["inputs"] | a["inputs"] | fingerprints([reg,atlas])
        for r in a["records"]:
            s = r.get("selected")
            if r["tree"] not in old and s and s["actions"]:
                profiles.setdefault(r["tree"],dict(tree=r["tree"],site=r["site"],park=s["station"]["park"],
                                    preregistered_basis=str(atlas)))
    prev = temporal/"protocol.json"
    history = read(prev)
    if history["catalogue"] != str(source):
        raise ValueError("Prior early poses must be from the same original site")
    files |= history["inputs"] | fingerprints([prev])
    for t in history["jobs"]:
        n = t["tree"]
        if n in old or n in profiles:
            continue
        receipt = temporal/"attempts"/(t["id"]+".json")
        r = read(receipt)
        if r["counts"]["early"] == 0:
            continue
        if t != r["job"]:
            raise ValueError("Prior pose does not match its native wrist receipt")
        files |= r["sources"] | fingerprints([receipt])
        profiles[n] = {k:t[k] for k in ("tree","site","park")} | dict(preregistered_basis=str(receipt))
    ids = sorted(profiles,key=lambda n:digest(SEED,"capture",n))
    if len(ids) < 12 or set(ids)&old or any(match[r["site"]] != n for n,r in profiles.items()):
        raise ValueError("Require enough distinct correct-site native validation trees")
    jobs = [profiles[n] | dict(id=f"w{n:03d}",fold="test",contexts=contexts(n)) for n in ids]
    require_hashes(files)
    scope = ("Transfer only for the frozen auxiliary models. Original-world trees disjoint from their V43 "
             "fit, calibration and test trees; not necessarily unseen by the frozen VLA. Canonical and "
             "controlled signed offsets reported separately, no grasp action.")
    root.mkdir(exist_ok=False,parents=True)
    save(root/"protocol.json",p | dict(inputs=files,study=SCHEMA,scope=scope,seed=SEED,base_fit=str(fit),
         base_scores=str(bank),reserve_s=timing_reserve(data),excluded_trees=sorted(old),jobs=jobs,
         partitions=dict(train=[],calibration=[],test=ids)))
    print(json.dumps(dict(trees=ids,recorded_offsets_mm=[1000*x for x in OFFSETS_M],
                          contexts=len(ids)*len(OFFSETS_M))),flush=True)


def assess(root, scored, output):
    p = read(root/"protocol.json")
    s = read(scored)
    if p.get("study") != SCHEMA or s["schema"] != SCORED or s["folds"] != p["partitions"]:
        raise ValueError("Not the untouched, tree-disjoint registered transfer bank")
    signed = p["inputs"] | s["inputs"] | fingerprints([root/"protocol.json",scored,Path(__file__)])
    require_hashes(signed)
    learners = {k: ViewValue(Path(p["base_fit"]),k) for k in LEARNERS}
    selection = {}
    for r in p["jobs"]:
        selection[r["tree"]] = r
    kinds = Counter()
    rows = []
    for r in s["rows"]:
        tree = selection[r["tree"]]
        if r["context"] not in tree["contexts"] or r["site"] != tree["site"]:
            raise ValueError("Unregistered context in the transfer benchmark")
        f = r["first"]
        k = trigger(f["action"], f["margin"])
        kinds[k or "no_retry"] += 1
        if k is None:
            continue
        choices = {}
        for name in CHOICES:
            travel = r["options"][name]["planned_s"]
            budget = travel+p["reserve_s"][name]+RESTORED_FRAME_S
            choices[name] = dict(planned_s=travel, reserve_s=budget, admitted=budget*1e9 <= MAX_SIM_NS)
        fixed = {name: select(name,choices,{}) for name in CHOICES}
        probs = {k:dict(zip(CHOICES,h.predict(r).tolist(),strict=True)) for k,h in learners.items()}
        accepted = fixed | {name:select("learned",choices,value) for name,value in probs.items()}
        outputs = {name: result(r, option) for name,option in accepted.items()}
        outputs["stop"] = result(r,"stop")
        outputs["observed_oracle"] = max((outputs["stop"],*(outputs[k] for k in CHOICES)),
                                         key=lambda d:d["utility"])
        rows.append(r | dict(phase_reason=k,options_meeting_budget=choices,probabilities=probs,results=outputs))
    covariates = {
        "all_eligible": rows,
        "canonical_only": [r for r in rows if r["context"]["jaw_offset_m"] == 0.],
        "controlled_both_sides": [r for r in rows if r["context"]["jaw_offset_m"] != 0.],
        **{name:[r for r in rows if r["phase_reason"]==name] for name in (
            "premature_close","low_margin_close","low_margin_pregrasp")},
    }
    endpoints = {key:{name:stats(subset,[r["results"][name] for r in subset]) for name in (
                        "stop",*CHOICES,*LEARNERS,"observed_oracle")} for key,subset in covariates.items()}
    save(output,dict(inputs=signed,eligible_rows=rows,screen=kinds,coverage=s["counts"],endpoints=endpoints,
         scope="Frozen policy transfer on motion-derived observations with budget masked before comparison. "
               "Costs do not include any live retry control planning or end-to-end task. No model fit here."))
    print(json.dumps(dict(coverage=s["counts"],screen=kinds,main=endpoints["all_eligible"])),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","assess"))
    for k in ("previous","fit","bank","temporal","root","scored","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--atlases",nargs="+",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.mode == "freeze" and all((a.previous,a.fit,a.bank,a.atlases,a.temporal)):
        freeze(a.previous,a.fit,a.bank,a.atlases,a.temporal,a.root)
    elif a.mode == "assess" and a.scored and a.output:
        assess(a.root,a.scored,a.output)
    else:
        p.error("Specify the original model, complete independent park proofs or the new scores")
