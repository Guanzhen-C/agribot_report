"""Record wide-camera teacher corrections from causal, actually visited training states."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from . import orchard_vla_recovery_capture as recovery
from .approach_capture import fingerprints, require_hashes
from .check_continuous_action_lineage import audit
from .joint_stations import read
from .observe_wider_overview import WIDE_FOV


def contact_time(rows):
    for row in rows:
        for p, q, _ in row["contacts"]:
            if ("::manipulator_finger" in p and q.endswith("::fruit_body")
                    or q.startswith("orchard_geometry::")):
                return round(row["sim_s"]*1.e9)
    return None


def select_frontier(rows, first_contact):
    eligible = [r for r in rows if first_contact is None or r["stamp"] < first_contact-100_000_000]
    if len(eligible) < 5:
        return []
    # Sample distinct, already-visited positions before contact, stopping or exhaustion.
    selected = [eligible[-1]]
    for row in reversed(eligible[:-1]):
        if all(r["stamp"]-row["stamp"] >= 480_000_000 and
               np.linalg.norm(r["tcp"][:3]-row["tcp"][:3]) >= .045 for r in selected):
            selected.append(row)
        if len(selected) == 3:
            break
    return list(reversed(selected))


def checked_packets(root, spec, manifest):
    rows = read(manifest)["rows"]
    roster = [r for r in rows if r["site"]==spec["site"]]
    trees = {r["tree"] for r in roster}
    if (len(trees)!=1 or any(r["split"]!="train" for r in roster)
            or any(r["tree"] in trees and r["split"]!="train" for r in rows)):
        raise ValueError("A holdout must not provide wide correction supervision")
    proof = audit(root)
    if proof["closed_loop_complete"] or proof["physically_broken"] or proof["finished"] < 5:
        raise ValueError("An unfinished real VLA approach must seed this correction")
    source = read(root/"protocol.json")
    mission = root/"scene/rdk/mission.json"
    contact = root/"native_gripper_contact.jsonl"
    if (source["site"]!=spec["site"] or not np.allclose(source["park"],spec["park"],rtol=0.,atol=1.e-6)
            or not source.get("native_gripper_observer") or not math.isclose(
                read(mission).get("research_overview_hfov_rad",0.),WIDE_FOV,rel_tol=0.,abs_tol=1.e-8)):
        raise ValueError("The recorded run differs from the same parked wide-camera orchard case")
    with contact.open() as stream:
        first = contact_time(map(json.loads,stream))
    rows = []
    for p in sorted(root.glob("chunk_????.json")):
        report = read(p)
        if not report.get("finished") or not report.get("issued"):
            continue
        src = p.with_suffix(".npz")
        if report["observation"] != src.name:
            raise ValueError("The VLA action and synchronized observation have different identities")
        with np.load(src,allow_pickle=False) as raw:
            q, pose, stamp = raw["joints"],raw["measured"],int(raw["sampled_ns"])
            if (q.shape!=(8,) or pose.shape!=(8,) or not np.isfinite(np.r_[q,pose]).all()
                    or raw["observations"].shape!=(2,3,256,256) or stamp!=report["stamp_ns"]):
                raise ValueError("The source was not the actual VLA feedback packet")
        rows.append(dict(raw=src,trace=p,joints=q,tcp=pose,stamp=stamp,
                         region="pre_contact" if first is not None else "unfinished_approach"))
    selection = select_frontier(rows, first)
    if not selection:
        raise ValueError("No distinct causal state remains before the recorded stop")
    pins = proof["inputs"] | fingerprints([contact,mission,manifest,Path(__file__),
        root/"scene/vehicle.urdf",*(r["raw"] for r in selection)])
    require_hashes(pins)
    print(json.dumps(dict(site=spec["site"],first_external_contact_ns=first,
        correction_seed_ns=[r["stamp"] for r in selection])),flush=True)
    return selection,pins


def run(a):
    import full_local as engine

    prepare = engine.prepare

    def wide(*args,**kwargs):
        model = prepare(*args,**kwargs)
        folder = args[1] if len(args)>1 else kwargs["scene"]
        world = folder/"world.sdf"
        xml = ET.parse(world)
        node = xml.find(".//link[@name='base_link']/sensor[@name='apple_task_overview']/camera/horizontal_fov")
        if node is None or math.isclose(float(node.text),WIDE_FOV):
            raise RuntimeError("Expected the original overview mount before lens calibration")
        node.text = str(WIDE_FOV)
        xml.write(world,encoding="utf-8")
        model["research_overview_hfov_rad"] = WIDE_FOV
        (folder/"rdk/mission.json").write_text(json.dumps(model)+"\n")
        return model

    def frozen(_,spec):
        return checked_packets(a.source,spec,a.manifest)

    with patch.object(engine,"prepare",wide),patch.object(recovery,"packets",frozen):
        recovery.run(a.reference,a.bench,a.fixed_plugin,a.source,a.source,a.output)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","reference","manifest","bench","fixed-plugin","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
