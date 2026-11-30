"""Verify original native VLA, route, pad, release and stationary custody records."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .heldout_results import native_pad_counts, unique
from .joint_stations import read, save
from .orchard_anchor_native_handoff import SCHEMA


def audit(roots, output):
    sig = fingerprints([Path(__file__)])
    rows = []
    for root in roots:
        lock = root/"protocol.json"
        cfg = read(lock)
        if cfg["schema"]!=SCHEMA:
            raise ValueError("Use the signed native reference trial")
        require_hashes(cfg["inputs"])
        sig |= cfg["inputs"]|fingerprints([lock])
        for role in cfg["roles"]:
            base = root/role
            ledger = root/(role+".json")
            manifest = base/"scene/rdk/mission.json"
            h = base/"harvest.json"
            passed = base/"completed.json"
            authority = read(manifest)
            model, = authority["pickup_stops"][0]["target_models"]
            if authority["paper_target_site"]!=cfg["job"]["site"] or any(
                    authority[x] for x in ("can_required_for_motion","hpm6750_enabled")):
                raise ValueError("Trial changed the target or software-only environment")
            receipt = read(ledger)
            code = receipt["process_exit"]
            events = read(h)["events"]
            ramp = unique(events,"native_anchor_ramp_issued")
            close = unique(events,"task_policy_step",action="CLOSE",guard_state="at_stem",accepted=True,model=model)
            contact = unique(events,"stem_contacts_confirmed",model=model)
            detach = unique(events,"stem_detached_from_tree",model=model)
            deposit = unique(events,"fruit_deposited",model=model)
            finish = unique(events,"vla_task_completed",model=model,scripted_demonstration=False)
            motion = unique(events,"native_anchor_route_measured",role=role)
            reasons = unique(events,"native_anchor_failed")
            checks = [x["angle"] for x in events
                      if x["event"]=="chain_candidate_verified" and x["labels"]==[1,1,1,1]]
            advanced = unique(events,"task_policy_step",action="ADVANCE",guard_state="pregrasp",accepted=True,model=model)
            n = native_pad_counts(contact,model) if contact else [0,0]
            if (ramp and (not close or close["policy"]!="SmolVLA" or ramp["age_s"]>10.) or
                    (detach and not all(n)) or (deposit and not detach)):
                raise ValueError("Unexpected contact authority or custody change")
            okay = False
            if passed.is_file():
                completed = read(passed)
                okay = bool(completed["inside"] and completed["model"]==model and finish and deposit and
                            motion and close and ramp and all(n))
            if (code==0)!=okay:
                raise ValueError("A native process exit does not agree with measured stationary custody")
            anchors = sorted(base.glob("anchor_*.npz"))
            files = [h,manifest,ledger,base/"arm_commands.jsonl",base/"gazebo_harvest.mp4",passed,*anchors]
            sig |= fingerprints(p for p in files if p.is_file())
            rows.append(dict(root=str(root),role=role,tree=cfg["job"]["tree"],site=cfg["job"]["site"],
                             process_exit=code,native_advance=bool(advanced),shutter_count=len(anchors),
                             route=motion,approach_angles=checks,bilateral=n,closure_issued=bool(ramp),
                             deposited=bool(deposit),stationary_complete=okay,
                             error=reasons["error"] if reasons else None))
    require_hashes(sig)
    save(output,dict(inputs=sig,rows=rows,scope="Annotated fruit, actual stationary simulation. "
        "Pre-motion vetoes are not optical or grasp outcomes. No driven retention test."))
    print(json.dumps([{k:r[k] for k in ("role","native_advance","shutter_count","approach_angles",
                                        "closure_issued","stationary_complete","error")} for r in rows]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,action="append",type=lambda s:Path(s).resolve())
    p.add_argument("--output",required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    audit(a.root,a.output)
