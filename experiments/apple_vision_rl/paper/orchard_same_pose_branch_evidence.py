"""Separate real view-ray restitution from original SmolVLA action recovery."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import orchard_pose_conditioned_evidence as evidence
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_branch_view_capture import PROFILES, N_SIDES
from .orchard_branch_view_evidence import contrasts, depth_evidence
from .orchard_oblique_views import MENU
from .orchard_phase_gate import trigger
from .orchard_same_pose_branch_probe import (FIX_LENGTHS, FIX_R, PROBE, SCHEMA, fixture_name, probe_reason)
from .stem_match_plan import pose_gap


VERIFIED = "same-measured-pose-branch-probe-evidence-v1"
MIN_OBSERVED_GAIN = .25


@contextmanager
def observed_probe():
    # An unconditional observation here is an assay, not a policy-triggered retry.
    old = evidence.trigger
    evidence.trigger = probe_reason
    try:
        yield
    finally:
        evidence.trigger = old


def shapes(path):
    world = ET.parse(path).find("world")
    for length in FIX_LENGTHS:
        item, = world.findall(f"model[@name='{fixture_name(length)}']")
        if item.findtext("static")!="true":
            raise ValueError("The experimental twig must be rigid during each case")
        for m in ("visual","collision"):
            shape, = item.findall(f"link/{m}/geometry/cylinder")
            if (float(shape.findtext("length")),float(shape.findtext("radius")))!=(length,FIX_R):
                raise ValueError("Render and collider do not show the same rigid fixture")


def validate_profile(row,geom,trace):
    profile = row["context"]["profile"]
    index = row["context"]["index"]
    current = [e for e in trace if e["event"]=="matched_branch_ready" and e["index"]==index]
    if len(current)!=1:
        raise ValueError("Raw exposure did not follow one known physical twig placement")
    r, = current
    if r["profile"]!=profile or r["sim_time"]*1e9>=row["first"]["wrist_ns"]:
        raise ValueError("Wrong twig placement order or stale first exposure")
    if profile=="clear":
        if r["receipt"] is not None or r["planned"] is not None:
            raise ValueError("A fixture was left in the clear condition")
        return None
    old = geom["fixture_geometry"]["proposals"][profile]
    obs = r["receipt"]
    if (r["planned"]!=old or obs["model"]!=fixture_name(old["length_m"]) or
            not obs["open_arm_valid"] or obs["vertices"]!=2*N_SIDES+2 or
            obs["triangles"]!=4*N_SIDES or max(pose_gap(obs["observed"],old["pose"]))>1e-6):
        raise ValueError("The recorded measured collider conflicts with the original geometry")
    return old


def measured_fraction(rows):
    f = [r["observed_fraction"] for r in rows if r["observed_fraction"] is not None]
    return float(np.mean(f)) if f else None


def contrast_for_case(rows):
    main = contrasts(rows)
    index = defaultdict(dict)
    for r in rows:
        index[r["tree"]][r["profile"]] = r
    for out in main:
        results = {}
        for side,other in (("minus","plus"),("plus","minus")):
            r = index[out["tree"]].get(side,{})
            expected = "aimed_"+side
            control = "aimed_"+other
            d = r.get("view_depth",{})
            before = r.get("initial_depth",{}).get("observed_fraction")
            four = {k:measured_fraction(d.get(k,[])) for k in ("stay","retreat",expected,control)}
            if before is None or any(v is None for v in four.values()):
                results[side] = dict(available=False)
                continue
            profit = min(before,four["stay"],four["retreat"],four[control])-four[expected]
            results[side] = dict(available=True,initial=before,candidate=four[expected],opposite=four[control],
                                 retreat=four["retreat"],stay=four["stay"],gain=profit,
                                 ray_restitution=profit>=MIN_OBSERVED_GAIN)
        out["optical_contrasts"] = results
        out["two_sided_optical_switch"] = out["matched_actual_view"] and all(
              s.get("ray_restitution",False) for s in results.values())
    return main


def audit(root,out):
    lock = root/"protocol.json"
    cfg = read(lock)
    if cfg["schema"]!=SCHEMA or tuple(cfg["menu"])!=MENU:
        raise ValueError("Need the single measured-pose matched probe")
    signed = cfg["inputs"]|fingerprints([lock,Path(__file__)])
    require_hashes(signed)
    rows,jobs = [],[]
    for job in cfg["jobs"]:
        who = job["id"]
        sub = root/who
        end = root/"attempts"/(who+".json")
        receipt = read(end)
        if receipt["job"]!=job:
            raise ValueError("Frozen pose or fixture order changed")
        require_hashes(receipt["inputs"])
        signed |= receipt["inputs"]|fingerprints([end])
        traces = sub/"harvest.json"
        gh = sub/"measured_geometry.json"
        status = receipt["exit_code"]
        here = []
        failure = None
        if traces.is_file():
            h = read(traces)
            mission = read(sub/"scene/rdk/mission.json")
            if (mission["can_required_for_motion"] or mission["hpm6750_enabled"] or
                    mission["paper_target_site"]!=job["site"] or h["harvested"] or
                    any(e["event"] in {"stem_contacts_confirmed","stem_detached_from_tree","task_action_executed"}
                        for e in h["events"])):
                raise ValueError("An experimental observation unexpectedly triggered contact or drive")
            failure = next((e["error"] for e in reversed(h["events"]) if e["event"]=="oblique_view_failed"),None)
            shapes(sub/"scene/world.sdf")
            if (sub/"summary.json").is_file():
                s = read(sub/"summary.json")
                if s["native"]["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]] or s["physical_can"]:
                    raise ValueError("Changed frozen policy or privately isolated simulation")
            if receipt["records"]:
                geom = read(gh)
                signed |= fingerprints([gh])
                for f in map(Path,receipt["records"]):
                    if f.parents[1]!=sub:
                        raise ValueError("Raw context crosses between trees")
                    with observed_probe():
                        try:
                            row = evidence.context(f,job,h["events"],signed)
                        except (ValueError,KeyError) as error:
                            raise ValueError(f"{f}: {error}") from error
                    row.update(profile=row["context"]["profile"],id=who)
                    if "first" in row:
                        fixture = validate_profile(row,geom,h["events"])
                        pp = read(f)
                        if (max(pose_gap(pp["canonical"],geom["canonical"]))>1e-8 or
                                max(pose_gap(pp["body"],geom["base"]))>.004):
                            raise ValueError("Matched observations do not share one actual parked state")
                        first = row["first"]
                        row["native_trigger"] = trigger(first["action"],first["margin"])
                        if (row["trigger"] if row["trigger"]!=PROBE else None)!=row["native_trigger"]:
                            raise ValueError("Assay enrollment must not be reported as a native VLA trigger")

                        def rays(raw):
                            return depth_evidence(raw["path"],geom["stem_points"],fixture)

                        row["initial_depth"] = rays(row["initial"])
                        row["view_depth"] = {k:[rays(v) for v in a["views"]] for k,a in row["options"].items()}
                    here.append(row)
            if Counter(x["status"] for x in here)!=receipt["counts"] or len(here)!=len({r["profile"] for r in here}):
                raise ValueError("Native episodes and recorded fixture cases disagree")
        jobs.append(dict(tree=job["tree"],id=who,status=status,failure=failure))
        rows.extend(here)
    comparison = contrast_for_case(rows)
    stats = {}
    for profile in PROFILES:
        part = [r for r in rows if r["profile"]==profile]
        stats[profile] = dict(reached=sum("first" in r for r in part),original_triggers=sum(bool(r.get("native_trigger")) for r in part),
              options={k:dict(measured=sum(k in r["outcomes"] for r in part),
                              approved=sum(r["outcomes"].get(k,False) for r in part)) for k in MENU})
    save(out,dict(schema=VERIFIED,inputs=signed,source=str(lock),jobs=jobs,rows=rows,stats=stats,matched=comparison,
         scope="Independent capture of all certified views on known physical poses. Optical restitution and "
               "unmodified VLA votes are distinct measurements. No automatic retry, grasp or base motion."))
    print(json.dumps(dict(stats=stats,comparison=comparison)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    audit(a.root,a.output)
