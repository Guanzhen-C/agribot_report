"""Reissue both learned controlled profiles with newly observed landmark poses."""

import argparse
from pathlib import Path

from . import orchard_guarded_anchor_schedule as anchors, orchard_guarded_mobile as study
from . import orchard_guarded_validation_scene as scene
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_oblique_mobile import METHOD, out_path
from .stem_match_plan import pose_gap


REVISION = "fresh_physical_landmarks_preserve_sightline_v1"


def freeze(previous,optical,out):
    source,actual = previous/"protocol.json",previous/"audited/verified.json"
    p,v,o = map(read,(source,actual,optical))
    if (p["validation_scene"]!=scene.REVISION or len(p["jobs"])!=6 or not any(
            r.get("handoff",{}).get("stroke") and r.get("error")=="Fresh depth did not support an independent canonical stem axis"
            for r in v["rows"])):
        raise ValueError("Use the full paired test with an observed later landmark veto")
    if not any(i.get("_forecast_canonical_mid",[0])[0]>i.get("_deadline_canonical_0",[999])[0]
               for i in o["summary"].values()):
        raise ValueError("No actual loss of visible stem depth at the backward landmark movement")
    files = p["inputs"]|v["inputs"]|o["inputs"]|fingerprints([source,actual,optical,Path(__file__),Path(anchors.__file__)])
    require_hashes(files)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    for j in p["jobs"]:
        if j["role"]!="learned":
            continue
        left = Path(j["branch"])
        right = out/j["id"]/left.name
        path = Path(f"tree_{j['tree']:03d}")/METHOD
        (right/path).mkdir(parents=True)
        c,h,t = right/"comparison.json",right/path/"cohort.json",right/path/"trial.json"
        save(c,read(left/c.name)|dict(inputs=files,landmark_reissue=REVISION))
        save(h,read(left/path/h.name))
        prior = read(left/path/t.name)
        save(t,prior|dict(inputs=prior["inputs"]|fingerprints([c,h])))
        jobs.append(j|dict(branch=str(right),inputs=fingerprints([c,h,t])))
    save(out/"protocol.json",p|dict(inputs=files,jobs=jobs,landmark_reissue=REVISION,
         scope="Post-diagnostic reissue on the same two learned controlled profiles. New physical landmark "
               "positions only; no reuse of early side images as terminal evidence, no weaker closure or driving checks."))


def audit(root,out):
    scene.audit(root,out)
    result = read(out/"verified.json")
    manifest = read(root/"protocol.json")
    sources = result["inputs"] | fingerprints([out/"verified.json",Path(__file__)])
    rows = []
    for job in manifest["jobs"]:
        run = out_path(job)
        h = read(run/"harvest.json")["events"]
        guide = unique(h,"guarded_fresh_anchor_plan")
        applied = [p for p in h if p["event"]=="guarded_fresh_anchor_observed"]
        if applied:
            targets = guide["options"][guide["chosen"]]["goals"]
            for event,target in zip(applied,targets):
                pair = unique(h,"native_optical_joint_sync",frame=event["frame"],accepted=True)
                gap = pose_gap(event["actual"],target)
                if (not pair or pair["depth_stamp_ns"]!=event["stamp"] or
                        gap[0]>.0015 or gap[1]>.012 or event["goal"]!=target or
                        event["stamp"]<=round(guide["sim_time"]*1e9)):
                    raise ValueError("A later anchor was not a fresh exposure at the independently checked waypoint")
        rows.append(dict(job=job["id"],plan=guide,applied=applied,error=(unique(h,"failed") or {}).get("error")))
    require_hashes(sources)
    save(out/"verified_landmarks.json",dict(revision=REVISION,inputs=sources,rows=rows))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","optical","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.optical,a.root)
    elif a.command=="batch":
        study.__spec__ = __spec__
        study.batch(a.root)
    elif a.command=="run":
        with scene.private_validation(), anchors.install():
            study.run(a.root,a.job)
    else:
        audit(a.root,a.output)
