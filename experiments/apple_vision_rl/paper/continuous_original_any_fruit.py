"""Activate original nearby fruit without disclosing any target identity to the VLA."""

import argparse
import json
import math
from pathlib import Path
import re
from unittest.mock import patch

from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_joint_live as joint
from . import continuous_orchard_live as live
from . import continuous_sim_collision_probe as collision
from . import continuous_wrist_contact_live as wrist
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


MAX_RADIUS_M = .80
MAX_ACTIVE = 6


def local_sites(inventory, centre, reference):
    available = {}
    for row in inventory:
        site = row["site"]
        x,y,z,*_ = row["socket_pose"]
        if re.fullmatch(r"background_(0|[1-9][0-9]*)",site) and .47 <= z <= .92:
            d = math.hypot(x-centre[0],y-centre[1])
            if d <= MAX_RADIUS_M:
                available[site] = d
    if reference not in available or len(available)<2:
        raise ValueError("The witnessed original stop must contain multiple nearby physical candidates")
    context = sorted((s for s in available if s!=reference),key=lambda k:(available[k],k))
    return [reference,*context[:MAX_ACTIVE-1]]


def trace_rows(path):
    if path.is_file():
        with path.open() as stream:
            return [json.loads(line) for line in stream if line.endswith("\n")]
    return []


def taken_model(physical, accepted, *, contact_only=False):
    valid = set(accepted)
    breaks = {r["fruit"] for r in physical if r.get("fruit") in valid and r["event"]=="break"}
    if len(breaks)>1:
        raise RuntimeError("More than one fruit detached in a single-pick experiment")
    if breaks:
        return next(iter(breaks))
    if contact_only:
        return None
    return next((r["fruit"] for r in physical if r.get("fruit") in valid and r["event"]=="established_grip"),None)


def run(args):
    import full_local as engine

    spec = live.witnessed_reference(args.reference,args.bench)
    inventory = read(args.inventory)
    require_hashes(inventory.get("inputs", {}))
    sites = local_sites(inventory["rows"],spec["park"],spec["site"])
    prepare, wait, custody = engine.prepare, live.wait_event, live.custody
    emit, receipt = live.save, joint.receipt
    activated = {}

    def activate(world,mission,requested,bounds):
        if list(requested)!=sites:
            raise ValueError("The registered original local fruit cohort changed")
        original = world.find("model[@name='orchard_background_apples']/link")
        indices = [int(site.split("_")[1]) for site in sites]
        anchors = {site:list(map(float,original.find(f"visual[@name='{site}_apple']/pose").text.split()))
                   for site in sites}
        result = engine.promote_fruit(world,mission,indices,bounds)
        for s,idx in zip(sites,result,strict=True):
            name = f"harvest_apple_{idx}"
            pose = world.find(f"model[@name='{name}']/pose")
            if list(map(float,pose.text.split()))!=anchors[s]:
                raise ValueError("A physical apple must stay at its exact original location and orientation")
        return result

    def prepare_local(*positional,**keywords):
        if keywords.get("paper_sites")!=[spec["site"]] or keywords.get("park_pose")!=spec["park"]:
            raise ValueError("Only the independently witnessed original parked scene may be expanded")
        with patch.object(engine,"paper_targets",activate):
            doc = prepare(*positional,**(keywords | {"paper_sites":sites}))
        actual, = doc["pickup_stops"]
        activated.update(zip(actual["target_models"],sites,strict=True))
        displayed = actual | {"target_models":[actual["target_models"][0]]}
        # Stock setup only needs one initial anchoring identifier. The on-disk plant and
        # MoveIt retain the original complete fruit set; custody below observes all of them.
        return doc | {"pickup_stops":[displayed]}

    def anchor_all(arm,trace,event,_model):
        if event!="anchored":
            raise ValueError("Unexpected initialization event")
        for name in activated:
            wait(arm,trace,event,name)

    def physical_custody(arm,_model,trace,state):
        physical = trace_rows(trace)
        chosen = taken_model(physical,activated,contact_only=True)
        if chosen is None:
            return
        state["taken_original_site"] = activated[chosen]
        state["taken_model"] = chosen
        custody(arm,chosen,trace,state)

    def registered(path,doc):
        if path.name=="protocol.json":
            doc |= dict(inputs=doc["inputs"]|fingerprints([args.inventory,Path(__file__)]),
                        active_original_fruit=activated.copy(),task_identities_on_wire=False,
                        scope="Software-only native VLA trial. Any originally positioned activated fruit may be picked.")
        return emit(path,doc)

    def checked(root):
        mission = root/"scene/rdk/mission.json"
        trace = root/"stem_trace.jsonl"
        reported = read(root/"result.json")
        def settle_read(path):
            doc = read(path)
            if path != mission:
                return doc
            cohort, = doc["pickup_stops"]
            if set(cohort["target_models"])!=set(activated) or set(doc["training_fruit_sites"].items())!=set(activated.items()):
                raise ValueError("The audited scene changed the original physical cohort")
            model = taken_model(trace_rows(trace),activated) or cohort["target_models"][0]
            if reported.get("taken_model") not in (None,model):
                raise ValueError("The stable-tray claim refers to another fruit")
            return doc | {"pickup_stops":[cohort | {"target_models":[model]}]}
        with patch.object(joint,"read",settle_read):
            result = receipt(root)
        return result | {"activated_original_fruit":activated.copy(),"picked_original_site":reported.get("taken_original_site")}

    args.collision_mode = collision.ENFORCE
    if args.prepare_only:
        args.output.mkdir(parents=True,exist_ok=False)
        scene = args.output/"scene"
        prepare_local(spec["source"],scene,True,park_pose=spec["park"],whole_task=True,
                      wood_cache=spec["wood"],paper_sites=[spec["site"]])
        file = scene/"rdk/mission.json"
        save(args.output/"activation_only.json",dict(cohort=activated,inputs=fingerprints([
            args.inventory,file,scene/"world.sdf",Path(__file__)]),scope="Scene validation, not a manipulation trial."))
        print(json.dumps({"activation_only":activated}),flush=True)
        return
    with (patch.object(engine,"prepare",prepare_local), patch.object(live,"wait_event",anchor_all),
          patch.object(live,"custody",physical_custody), patch.object(live,"save",registered),
          patch.object(joint,"receipt",checked)):
        (wrist.run if args.wrist else collision.run)(args)
    result = args.output/"joint_state_trial.json"
    save(args.output/"registered_multi_fruit_audit.json",dict(cohort=activated,receipt=str(result),
        evidence=fingerprints([result,args.output/"scene/rdk/mission.json",args.output/"stem_trace.jsonl"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference","bench","fixed-plugin","output","fit","inventory"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    p.add_argument("--wrist",action="store_true")
    p.add_argument("--prepare-only",action="store_true")
    run(p.parse_args())
