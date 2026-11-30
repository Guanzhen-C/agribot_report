"""Verify the fixed-world arm at a measured new stop, without claiming a drive."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_anchor_native_evidence as custody
from . import orchard_fixed_world_mobile as fixed
from . import orchard_matched_fixture_capture as capture
from . import orchard_mobile_reserved_parking as restraint
from . import orchard_native_scout_choice as native
from . import orchard_native_scout_evidence as learned
from . import orchard_terrain_spawn_diagnostic as spawn
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_mobile_scout import xy_yaw
from .stem_match_plan import pose_gap


REVISION = "measured-different-station-fixed-world-arm-v86"


def freeze(old, root):
    files = [old/name for name in ("geometry.json","verified_stops.json","arm_actual.json")]
    g, stops, measured = map(read,files)
    if stops["stable_repeats"]:
        raise ValueError("Use the complete mobile trial when a station passed both stops")
    armed = [row for row in measured["rows"] if row["planned"]]
    signed = g["inputs"] | measured["inputs"] | stops["inputs"] | fingerprints([*files,Path(__file__),Path(fixed.__file__)])
    opts = {(row["station"],row["repeat"]): row for row in stops["runs"] if row["passed"]}
    row = next((r for r in armed if (r["station"],r["repeat"]) in opts),None)
    if row is None:
        raise ValueError("No actual independently verified stop with both physical paths available")
    target = xy_yaw(row["base"])
    prep = read(Path(g["old_protocol"]))
    original = read(Path(g["native"]))
    sig = original["inputs"] | signed | fingerprints([Path(g["native"]),Path(prep["fixed_plugin"])])
    require_hashes(sig)
    root.mkdir(parents=True,exist_ok=False)
    cfg = original | dict(inputs=sig,stationary_world_revision=REVISION,qualified_station=row["station"],
          world_approach=g["world_approach"],actual_stop=row["base"],fixed_plugin=prep["fixed_plugin"],
          original_expected_base=original["expected"]["base"],job=original["job"] | dict(park=target),
          scope="Fresh stationary initialization at one actual driven station; no drive in this experiment.")
    save(root/"protocol.json",cfg)


def parked_scene(old, fixed_plugin):
    def prepare(source,scene,arm_only,*args,**kwargs):
        manifest = old(source,scene,arm_only,*args,**kwargs)
        path = scene/"world.sdf"
        doc = ET.parse(path)
        world = doc.find("world")
        model = world.find("model[@name='hil_ackermann']")
        node = model.find("pose")
        raw = list(map(float,node.text.split()))
        if not arm_only or manifest["can_required_for_motion"] or manifest["hpm6750_enabled"] or path.is_symlink():
            raise ValueError("Stationary research may not use real motion interfaces")
        z = spawn.corrected_height(spawn.wheel_clearance(path,model,raw)[1])
        if not -.13<=z-raw[2]<=.035:
            raise RuntimeError("Static replay spawn does not have plausible wheel clearance")
        raw[2] = z
        node.text = " ".join(map(str,raw))
        ET.SubElement(world,"plugin",name="stationary_research_fixed_parking",filename=fixed_plugin)
        doc.write(path,encoding="utf-8")
        return manifest

    return prepare


def observed_park(cfg):
    def park(arm,engage):
        if engage:
            now = arm.wait_observation()["base_in_world"]
            drift,axis = pose_gap(now,cfg["actual_stop"])
            shift,_ = pose_gap(now,cfg["original_expected_base"])
            if drift>.035 or axis>.05 or shift<.050:
                raise RuntimeError("Stationary replay missed the actually measured new vehicle stance")
            arm.event("stationary_measured_stop_replay",actual=now,shift_from_old_m=shift,
                      distance_to_driven_stop_m=drift,angle_to_driven_stop_rad=axis)
        return restraint.fixed(arm,engage)

    return park


def worker(root,role,out):
    import full_local
    from agribot_hil_apple.harvest import Harvester

    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("stationary_world_revision")!=REVISION or role not in cfg["roles"]:
        raise ValueError("No signed stationary replay")
    builder = fixed.actor_factory(native.actor,cfg,cfg["world_approach"])
    with (patch.object(native,"actor",builder),patch.object(capture,"twig_world",fixed.fixed_body),
          patch.object(full_local,"prepare",parked_scene(full_local.prepare,cfg["fixed_plugin"])),
          patch.object(Harvester,"parking_fixture",observed_park(cfg))):
        native.worker(root,role,out)


def audit(root):
    proof, choice = root/"verified_custody.json", root/"verified_choice.json"
    custody.audit([root],proof)
    learned.verify(root,proof,choice)
    cfg, p = read(root/"protocol.json"),read(choice)
    signed = p["inputs"] | fingerprints([root/"protocol.json",choice,Path(__file__)])
    results = []
    for row in p["rows"]:
        role = row["fixture"]
        loc = root/role
        h = read(loc/"harvest.json")["events"]
        start = unique(h,"stationary_measured_stop_replay")
        twig = unique(h,"fixed_world_collision_witness")
        rec = unique(h,"native_scout_fixture",profile=role)
        if row["native"]["stationary_complete"] and not (rec and twig and start):
            raise ValueError("Missing independent live pose or unchanged twig witness")
        if twig and (twig["world_motion_commanded"] or
                any(max(pose_gap(twig[key],cfg["physical_profiles"][role]["pose"]))>1e-6 for key in ("actual","collision"))):
            raise ValueError("The observation does not use the registered static twig")
        signed |= fingerprints([loc/"scene/world.sdf",loc/"harvest.json"])
        results.append(dict(profile=role,start=start,branch=twig,approach=rec,choice=row["chosen_side"],
                            complete=row["native"]["stationary_complete"],failure=row["native"]["error"],
                            bilateral=row["native"]["bilateral"]))
    save(root/"verified_fixed_world.json",dict(inputs=signed,rows=results,
         scope="Stationary development replay at an independently measured pose, not driven generalization."))
    print(json.dumps([dict(profile=z["profile"],complete=z["complete"],choice=z["choice"],
                          failure=z["failure"]) for z in results]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","worker","audit"))
    for key in ("root","old","output"):
        parser.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=key=="root")
    parser.add_argument("--role",choices=native.SIDES)
    a=parser.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command=="batch":
        with patch.object(native,"__spec__",__spec__):
            native.batch(a.root)
    elif a.command=="worker":
        worker(a.root,a.role,a.output)
    else:
        audit(a.root)
