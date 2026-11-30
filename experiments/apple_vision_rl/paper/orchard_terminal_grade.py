"""Join recorded ingress drift with unchanged wheel-support geometry."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints,require_hashes
from .cargo_curve import braking_arc
from .heldout_results import unique
from .joint_stations import footprint_rectangle,read,save
from .mobile_harvest_trials import checked
from .mobile_map import Grid,blocked_segment
from .route_arc_control import ForwardArc
from .terrain_replay import registered_mesh,support


def last_approach(raw, model, cue, terrain, wheels):
    records=[]
    with raw.open() as source:
        for number,line in enumerate(source,1):
            r=json.loads(line)
            if cue is not None and r["sim_time_sec"]>cue["sim_time"]:
                break
            vx,wz=r["drive_command"]
            x,y,z,*q=r["pose"]
            roll,pitch,yaw=Rotation.from_quat(q).as_euler("xyz")
            progress,lateral,heading=model.project([x,y],yaw)
            remaining=model.length-progress
            if not r["permitted"] or vx<=0. or not (-.03<remaining<.27) or abs(lateral)>.12:
                continue
            rates=r["measured_twist"]
            land=support(terrain,wheels,x,y,yaw)
            records.append(dict(line=number,sim_time_s=r["sim_time_sec"],pose=r["pose"],yaw=yaw,
                corrective_command=[vx,wz],observed=rates,lateral_m=lateral,heading_error_rad=heading,
                speed_excess_mps=rates[0]-vx,remaining_m=remaining,body_rpy=[roll,pitch,yaw],
                model_can_brake=model.can_brake([x,y],yaw,rates),**land))
    return records


def run(root,reference,output):
    cfg=checked(root)
    prior=checked(reference)
    cat=read(Path(cfg["catalogue"]))
    if cfg["catalogue"]!=prior["catalogue"]:
        raise ValueError("Do not compare unknown terrain frames")
    require_hashes(cat["fingerprints"])
    actual=Path(cat["source"])
    mesh,ground,wheels=registered_mesh(actual/"world.sdf",actual/"vehicle.sdf")
    inputs=fingerprints([Path(__file__),root/"trial.json",reference/"trial.json",mesh])
    results=[]
    for label,study,spec in (("registered_transfer",root,cfg),("development_reference",reference,prior)):
        for t in spec["trials"]:
            guard=Path(t["guard"])
            layout=Path(read(guard)["screening"])
            recipe=read(layout)
            selected,=[r for r in recipe["rows"] if r["pose_index"]==recipe["selected_pose"]]
            curve=selected["ingress"]["selected"]
            model=ForwardArc(tuple(curve["path"][0]),curve["arc_length_m"],curve["curvature_m_inv"],recipe["radius_m"])
            inputs.update(fingerprints([guard,layout]))
            for mode in t["order"]:
                r=study/"runs"/f"tree_{t['tree']:03d}_{mode}"
                if not (r/"mission.json").is_file():
                    continue
                mission,motor=[read(r/f) for f in ("mission.json","harvest.json")]
                map_path=Path(mission["manifest"]["mobile_research"]["map"]["research_yaml"])
                raster=Grid.read(map_path)
                raw=r/"nav_truth.jsonl"
                hull=footprint_rectangle(mission["manifest"]["mobile_research"]["map"]["footprint"],recipe["padding_m"])
                cue=unique(motor["events"],"native_checked_wrist_cue")
                rows=last_approach(raw,model,cue,ground,wheels)
                segment=rows[-1] if rows else None
                if segment:
                    trail=braking_arc(*[segment["pose"][:2],segment["yaw"],*segment["observed"]])
                    segment["braking_footprint_clear"]=blocked_segment(raster,trail,hull) is None
                contacts=set()
                if segment:
                    contact_log=r/"base_contacts.jsonl"
                    limit=segment["sim_time_s"]
                    with contact_log.open() as f:
                        for line in f:
                            item=json.loads(line)
                            if abs(item["sim_ns"]*1e-9-limit)>.2:
                                continue
                            for pair in item["pairs"]:
                                if not any("ground_collision" in p for p in pair):
                                    contacts.add(tuple(sorted(pair)))
                    inputs.update(fingerprints([contact_log]))
                terrain_rise=[math.degrees(d["rise_rad"]) for d in rows]
                results.append(dict(tree=t["tree"],mode=mode,experiment=label,status=mission["status"],
                    reason=mission.get("error"),peak_speed_excess_mps=max((d["speed_excess_mps"] for d in rows),default=None),
                    peak_absolute_yaw_rate=max((abs(d["observed"][1]) for d in rows),default=None),
                    support_rise_deg_range=[min(terrain_rise),max(terrain_rise)] if terrain_rise else None,
                    terminal=segment,unexpected_nonground_pairs_near_terminal=sorted(contacts),samples=rows))
                inputs.update(fingerprints([raw,r/"mission.json",r/"harvest.json",raster.path,raster.image_path]))
    save(output,dict(records=results,inputs=inputs,
         scope="Registered parked geometry plus last quarter-metre of measured ingress. Association is not a traction-model causal test."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","reference","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.root,a.reference,a.output)


if __name__=="__main__":
    main()
