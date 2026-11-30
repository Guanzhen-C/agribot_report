"""Test a same-budget terminal direction substitution with the real twig retained."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_capture_reserve_study as reserve, orchard_deferred_view_observations as side
from . import orchard_guarded_mobile as mobile
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_live_approach_support import COMPLETE, FAILURE, OFFSETS
from .orchard_oblique_mobile import METHOD, out_path


SCHEMA = "one-proven-pitch-replacement-same-query-budget-v60"
ROLES = ("shallower", "original")


def common_offsets(rows):
    support = []
    if len(rows)!=2:
        raise ValueError("Require two independent executions of the same registered diagnosis")
    for r in rows:
        banks = r["queries"]
        full,without = banks["full_scene"],banks["planning_without_twig"]
        empty = [0,None,None,None]
        if (r["outcome"]!="diagnosed" or len(r["original"])!=3 or
                any(y["labels"]!=empty for y in r["original"]+full["official"]) or
                not all(y["labels"]==COMPLETE for y in without["official"]) or
                full["straight"]["labels"]!=empty or without["straight"]["labels"]!=COMPLETE):
            raise ValueError("Need the original complete matched twig-specific collision diagnosis")
        ref = r["original"][0]["angle"]
        good = [q["angle"] for q in r["neighbourhood"] if q["labels"]==COMPLETE]
        support.append({o for o in OFFSETS if any(math.dist(g,[ref[0]+o[0],ref[1]+o[1]])<1e-9 for g in good)})
    return sorted(support[0]&support[1],key=lambda pair:(math.hypot(*pair),*pair))


def changed_direction(original,stem,delta):
    world = np.asarray(original,dtype=float)
    axis = np.asarray(stem,dtype=float)
    if (world.shape!=(3,) or axis.shape!=(3,) or not np.isfinite([*world,*axis,*delta]).all() or
            not math.isclose(np.linalg.norm(world),1.,abs_tol=1e-7) or
            not math.isclose(np.linalg.norm(axis),1.,abs_tol=1e-7)):
        raise ValueError("Require calibrated unit world and fruit stem directions")
    height = float(world@axis)
    if abs(height)>=.95:
        raise ValueError("Cannot rotate a nearly axial tool direction")
    azimuth,elevation = delta
    pitch = math.asin(height)+elevation
    along = Rotation.from_rotvec(azimuth*axis).apply((world-height*axis)/math.sqrt(1.-height**2))
    return (math.cos(pitch)*along+math.sin(pitch)*axis).tolist()


def freeze(prior,support,root):
    source,proof = prior/"protocol.json",support/"audited/support_verified.json"
    p,q = read(source),read(proof)
    common = common_offsets(q["rows"])
    if not common or common[0]!=(0.,.1):
        raise ValueError("The least-changing observed recovered direction is not the declared pitch-only alternative")
    delta = common[0]
    # The test scene is unchanged. This uses no labels from the new mobile runs.
    j = p["jobs"][0]
    if (p["camera_reserve_schema"]!=reserve.SCHEMA or any(v["tree"]!=j["tree"] or v["site"]!=j["site"]
            for v in p["jobs"])):
        raise ValueError("Candidate substitution must retain the measured-reserve route and target")
    original = Path(j["branch"])
    suffix = Path(f"tree_{j['tree']:03d}")/METHOD
    compare,cohort,trial = original/"comparison.json",original/suffix/"cohort.json",original/suffix/"trial.json"
    c0,h0,t0 = map(read,(compare,cohort,trial))
    cat = Path(j["catalogue"])
    item, = [r for r in read(cat)["sites"] if r["site"]==j["site"]]
    stem = Rotation.from_euler("xyz",item["socket_pose"][3:]).apply([0.,0.,1.])
    key = str(j["tree"])
    bank = c0["bank"][key]
    first,second,replaced = bank
    new = changed_direction(first["world_direction"],stem,delta)
    alternate = [first,second,replaced|dict(world_direction=new,
        nominal_planned_cost_s=first["nominal_planned_cost_s"])]
    signed = p["inputs"]|q["inputs"]|fingerprints([source,proof,Path(__file__),compare,cohort,trial,cat])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    jobs = []
    for cond in ROLES:
        branch = root/cond/original.name
        (branch/suffix).mkdir(parents=True)
        c,h,t = branch/compare.name,branch/suffix/cohort.name,branch/suffix/trial.name
        variant = alternate if cond=="shallower" else bank
        save(c,c0|dict(inputs=signed,bank=c0["bank"]|{key:variant},pitch_schema=SCHEMA,pitch_arm=cond))
        save(h,h0)
        save(t,t0|dict(inputs=t0["inputs"]|fingerprints([c,h])))
        jobs.append(j|dict(id=cond,branch=str(branch),inputs=fingerprints([c,h,t])))
    # Only an inherited cost prior is given to the unchanged forecast features.
    # The exact live whole-chain planner, never this prior, authorizes motion.
    save(root/"protocol.json",p|dict(inputs=signed,jobs=jobs,pitch_schema=SCHEMA,stem=stem.tolist(),
         common_offsets=common,delta=delta,original_bank=bank,changed_bank=alternate,
         cost_prior="Inherited nominal cost of direction 0; not a measurement of the proposed direction",scope=(
         "Same tree and route after the diagnostic; retain two existing candidates and replace the third. "
         "Original pregrasp permission, three-query bank, full live collision and timing gates, and native closure remain. "
         "The fixture is not removed in either physical run.")))


def audit(root,out):
    side.audit(root,out)
    p,d = read(root/"protocol.json"),read(out/"verified.json")
    rows,signed = [],d["inputs"]|fingerprints([root/"protocol.json",out/"verified.json",out/"deferred_verified.json"])
    for r in d["rows"]:
        j = r["job"]
        path = out_path(j)/"harvest.json"
        if not path.is_file():
            rows.append(dict(id=j["id"],result="before harvest"))
            continue
        expected = p["changed_bank"] if j["id"]=="shallower" else p["original_bank"]
        h = read(path)["events"]
        rejected,ranked = unique(h,FAILURE),unique(h,"online_terminal_forecast_choice")
        if rejected or ranked:
            bank = (rejected or ranked)["records" if rejected else "measurements"]
            if [{k:x[k] for k in expected[0]} for x in bank]!=expected:
                raise ValueError("The live comparison used a different menu or planning-query budget")
        else:
            bank = []
        rows.append(dict(id=j["id"],stage=r["stage"],full_task=r["full_task"],branch=r["run"],
                         open_stroke_m=.026 if r["handoff"]["stroke"] else None,
                         candidate_labels=[x["labels"] for x in bank],
                         fresh_anchors=len(r["applied"]),error=r["error"]))
        signed |= fingerprints([path])
    require_hashes(signed)
    save(out/"pitch_verified.json",dict(rows=rows,inputs=signed,scope=p["scope"]))
    print(json.dumps(rows),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","support","output"):
        parser.add_argument("--"+k,required=k=="root",type=lambda v:Path(v).resolve())
    parser.add_argument("--job")
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.support,a.root)
    elif a.command=="batch":
        mobile.__spec__ = __spec__
        mobile.batch(a.root)
    elif a.command=="run":
        if read(a.root/"protocol.json")["pitch_schema"]!=SCHEMA:
            raise RuntimeError("Require the original equal-query paired enrollment")
        reserve.run(a.root,a.job)
    else:
        audit(a.root,a.output)
