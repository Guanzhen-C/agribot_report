"""Teach reopening from real native empty pinches before reattempting the same fruit."""

import argparse
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_joint_observation import index_frames
from . import collect_visited_full_harvest as visited, register_latest_policy_handoffs as source
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "real-original-vla-empty-pinch-to-open-and-custody-v1"
PERTURBED = "physically_provoked_empty_close"
LOW_JAW = .008
OPEN_JAW = .0164


def contact_through(path,ns,advance,timeout=5.):
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        complete = path.read_text().rpartition("\n")[0] if path.is_file() else ""
        rows = [json.loads(line) for line in complete.splitlines()]
        # Gazebo writes via buffered ofstream. Hold the arm until the witness covers the requested timestamp.
        if rows and round(rows[0]["sim_s"]*1.e9)<=ns<=round(rows[-1]["sim_s"]*1.e9):
            return source.external_contact(r for r in rows if round(r["sim_s"]*1.e9)<=ns)
        advance()
    raise RuntimeError("Actual physical contact trace must cover before and after opening")


def empty_observations(rows, contact_ns, plant, point, attitude, limit):
    candidates = []
    true_axis = attitude.apply([0.,1.,0.])
    for row in rows:
        q,tcp = row["joints"],row["tcp"]
        if (not np.isfinite(np.r_[q,tcp]).all() or (contact_ns is not None and row["stamp"]>=contact_ns-150_000_000)
                or not .001 <= q[-2:].sum() <= LOW_JAW or abs(q[-2]-q[-1])>.0018
                or np.any(q[:6]<plant.lower+.024) or np.any(q[:6]>plant.upper-.024)
                or np.max(np.abs(q[:6]-visited.stock.STOW[:6]))<.24):
            continue
        distance,heading,inside = visited.bearing(tcp,point)
        if not .110<=distance<=.580:
            continue
        # Prefer an early avoidable empty squeeze, not an arm stalled at an extreme limit.
        priority = abs(distance-.21)+.05*(1.-heading)
        axis = Rotation.from_quat(tcp[3:7]).apply([0.,1.,0.])
        error = math.degrees(math.acos(np.clip(abs(axis@true_axis),0.,1.)))
        candidates.append((priority,row|dict(distance=float(distance),heading=float(heading),jaw_axis_error_deg=error,
            inside_frustum=bool(inside),role="actual_empty_close")))
    take = []
    for _,r in sorted(candidates,key=lambda v:(v[0],v[1]["stamp"])):
        if any(abs(r["stamp"]-t["stamp"])<800_000_000 or np.max(np.abs(r["joints"][:6]-t["joints"][:6]))<.15
               for t in take):
            continue
        take.append(r)
        if len(take)==limit:
            break
    return take


def enroll(a):
    corpus = read(a.admission)
    journeys = [r for r in corpus["recordings"] if not r.get("measured_xy_shift_m") and
                Path(r["proof"]).name=="verified_stow_to_tray.json" and (a.archive/r["site"]).is_dir()]
    pairs = []
    for row in journeys:
        original = Path(row["proof"]).parents[2]
        pairs.append((a.archive/row["site"],original))
    args = SimpleNamespace(manifest=a.manifest, fixed_plugin=a.fixed_plugin, per_tree=2,
                           pair=pairs, output=a.root, collection_only=True)
    initial_write = source.save

    def registered(path, contents):
        if path.name=="protocol.json":
            if any(row["correction_role"]!="actual_empty_close" or sum(row["archived_joints"][-2:])>LOW_JAW
                   for row in contents["tasks"]):
                raise ValueError("Do not label an ordinary open approach as an empty pinch")
            cfg = read(a.manifest)
            old_sources = contents.pop("excluded")
            held = sorted({r["tree"] for r in cfg["rows"] if r["split"]!="train"})
            refs = contents["inputs"]|corpus["inputs"]|fingerprints([a.admission,Path(__file__)])
            require_hashes(refs)
            contents |= dict(inputs=refs, empty_jaw_recovery=SCHEMA, excluded=held, no_eligible_source=old_sources,
                scope="Offline same-fruit recovery, before opening must match an actually visited empty pinch. No action replacement in the VLA runtime.")
        return initial_write(path,contents)

    with patch.object(source,"variants",empty_observations),patch.object(source,"save",registered):
        source.run(args)


def worker(a):
    spec = read(a.root/"protocol.json")
    if spec.get("empty_jaw_recovery")!=SCHEMA:
        raise ValueError("Use a signed off-target empty-pinch trial only")
    require_hashes(spec["inputs"])
    trial, = (t for t in spec["tasks"] if t["key"]==a.key)
    if trial["tree"] in spec["excluded"]:
        raise ValueError("The production validation tree cannot contribute this recovery")
    out = a.root/"trials"/a.key
    packet = Path(trial["from_archive"])
    original = Path(trial.get("capture_root",packet.parent))
    if not packet.is_relative_to(original):
        raise ValueError("The recovery archive must contain its original measured decision packet")
    if str(original/"native_gripper_contact.jsonl") not in spec["inputs"]:
        raise ValueError("The original empty-pinch trace must already be signed")
    plugins = ET.parse(original/"scene/world.sdf")
    plugin = plugins.find(".//plugin[@name='apple_research_gripper_observer']").attrib["filename"]
    if plugin not in spec["inputs"]:
        raise ValueError("Require the genuinely observed original contact source")
    contact_path = out/"native_gripper_contact.jsonl"
    raw_mount = visited.physical.mount_physics
    old = visited.rehearsed.trial.select
    verify = visited.verify

    def synthesize(scene,stem,trace,stiffness):
        raw_mount(scene,stem,trace,stiffness)
        xml = scene/"world.sdf"
        document = ET.parse(xml)
        insert = ET.SubElement(document.find("world"),"plugin",name="apple_research_gripper_observer",filename=plugin)
        ET.SubElement(insert,"trace").text = str(contact_path)
        document.write(xml,encoding="utf-8")

    def event_until(arm,ns):
        return contact_through(contact_path,ns,lambda:visited.recover.wait_sim(arm,.06))

    def reopen(arm,fruit,angles,depth):
        exact = visited.recover.joints(arm)
        staged = read(out/"visited_stage.json")
        now = arm.get_clock().now().nanoseconds
        if (not arm.parking_engaged or arm.report.get("physical_can") is not False or exact[-2:].sum()>LOW_JAW
                or event_until(arm,now) is not None):
            raise RuntimeError("The recorder must actually start with an isolated empty pinch before any new action")
        arm.environment(arm.wait_observation())
        arm.event("offline_empty_jaw_open_begin",joints=exact.tolist())
        visited.recover.checked_jaw(arm,.0089)
        visited.recover.wait_sim(arm,.30)
        reopened = visited.recover.joints(arm)
        end = arm.get_clock().now().nanoseconds
        if (reopened[-2:].sum()<OPEN_JAW or np.max(np.abs(reopened[:6]-exact[:6]))>.016 or event_until(arm,end) is not None
                or not staged["ready_ns"]<now<end):
            raise RuntimeError("Opening must be actually measured before the arm retracts, with no orchard contact")
        save(out/"empty_jaw_reopening.json",dict(initial_ns=now,opened_ns=end,
            original_joints=exact.tolist(),measured_open_joints=reopened.tolist(),schema=SCHEMA,
            origin=trial["correction_role"],archived_total_gap_m=sum(trial["archived_joints"][-2:])))
        arm.event("offline_empty_jaw_open_verified",joints=reopened.tolist())
        salvage = visited.stock.STOW[:6]
        arm.execute(arm.plan(arm.state(),arm.state([*salvage,*reopened[-2:]])))
        actual = visited.recover.joints(arm)
        if np.max(np.abs(actual[:6]-salvage))>.025 or actual[-2:].sum()<OPEN_JAW:
            raise RuntimeError("Retraction did not finish at the original measured safe stow")
        return old(arm,fruit,angles,depth)

    def full(found,trial):
        proof = verify(found,trial)
        reopened = found/"empty_jaw_reopening.json"
        evidence = read(reopened)
        before = index_frames(Path(proof["episode"])/"samples.jsonl")
        usable = [before[t] for t in sorted(before) if math.isfinite(before[t]["measured"][7])]
        if (not usable or usable[0]["measured"][7]>LOW_JAW or not any(
                evidence["initial_ns"]<=p["t_ns"]<=evidence["opened_ns"]+100_000_000 and p["measured"][7]>=OPEN_JAW for p in usable)):
            raise RuntimeError("Continuous observations must span the actual low-aperture to verified open transition")
        return proof|dict(empty_jaw_recovery=SCHEMA, opening=str(reopened),
                          signed=proof["signed"]|fingerprints([reopened,contact_path]))

    with (patch.object(visited.physical,"mount_physics",synthesize),patch.object(visited.rehearsed.trial,"select",reopen),
          patch.object(visited,"verify",full)):
        visited.worker(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("enroll","worker","campaign"))
    for name in ("root","manifest","fixed-plugin","archive","admission"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="root")
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode=="campaign":
        with patch.object(visited,"__spec__",__spec__):
            visited.campaign(a)
    else:
        (enroll if a.mode=="enroll" else worker)(a)
