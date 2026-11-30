"""Record paired original-orchard lenses against previously witnessed physical contacts."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys

from ..continuous_joint_observation import index_frames
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def contact_feedback(rows, contact_ns):
    eligible = []
    for stamp, row in rows.items():
        feedback = row["feedback_ns"]
        xyz = row["measured"][:3]
        if (type(feedback) is int and 0 <= contact_ns - stamp <= 125_000_000 and 0 <= stamp - feedback <= 55_000_000
                and len(xyz) == 3 and all(map(math.isfinite, xyz))):
            eligible.append((feedback, stamp, xyz))
    return max(eligible, key=lambda x: x[:2]) if eligible else None


def qualify(source, split):
    proof = Path(source["proof"])
    report = read(proof)
    if report.get("offset") != [0., 0., 0.] or "tree" not in report:
        return None
    if report["site"] != source["site"] or report["tree"] != source["tree"]:
        raise ValueError("A provenance row does not match its physical witness")
    episode = Path(report["episode"])
    pick, samples = episode.parents[1]/"physical_pick.json", episode/"samples.jsonl"
    signed = report["signed"]
    paths = [pick, samples, Path(report["reference"])]
    evidence = {str(p): signed[str(p)] for p in paths}
    require_hashes(evidence)
    physical = read(pick)
    grip, detached = physical["grip"], physical["break_event"]
    if (physical["site"] != source["site"] or grip["event"] != "established_grip"
            or grip["fruit"] != detached["fruit"] or detached["sim_s"] <= grip["sim_s"]):
        raise ValueError("Expected independently established contact before physical detachment")
    stamp = round(grip["sim_s"]*1.e9)
    selected = contact_feedback(index_frames(samples), stamp)
    if selected is None:
        return None
    feedback, sample, xyz = selected
    return dict(site=source["site"],tree=source["tree"],split=split,park=report["park"],
                reference=report["reference"],proof=str(proof),
                runs=[dict(grip_witness=dict(xyz_m=xyz,event_ns=stamp,feedback_ns=feedback,sample_ns=sample))],
                evidence=evidence|fingerprints([proof]))


def survey(a):
    splits = defaultdict(set)
    for row in read(a.manifest)["rows"]:
        splits[row["tree"]].add(row["split"])
    candidates = []
    for source in read(a.provenance)["sources"]:
        if source["scope"] != "physical_complete" or len(splits[source["tree"]]) != 1:
            continue
        witness = qualify(source, next(iter(splits[source["tree"]])))
        if witness is not None:
            candidates.append(witness)
    cases = {}
    for row in sorted(candidates,key=lambda r:(r["split"]=="train",r["tree"],r["site"])):
        cases.setdefault(row["tree"],row)
    if len(cases)<8:
        raise RuntimeError(f"Too few distinct signed original trees: {len(cases)}")
    a.output.mkdir(parents=True,exist_ok=False)
    pins = fingerprints([a.manifest,a.provenance,a.bench,a.fixed_plugin,Path(__file__)])
    save(a.output/"protocol.json",dict(cases=list(cases.values()),inputs=pins,
         scope="Stationary software Gazebo RGB only. Contact coordinates are annotation, never policy input."))
    observed = []
    for row in cases.values():
        site = row["site"]
        audit = a.output/f"{site}_witness.json"
        save(audit,row)
        target = a.output/site
        args = [sys.executable,"-u","-m","experiments.apple_vision_rl.paper.observe_wider_overview",
                "--reference",row["reference"],"--audit",str(audit),"--bench",str(a.bench),
                "--fixed-plugin",str(a.fixed_plugin),"--output",str(target)]
        with (a.output/f"{site}.log").open("w") as dst:
            returncode = subprocess.run(args,stdout=dst,stderr=subprocess.STDOUT,check=False).returncode
        outcome = target/"vision.json"
        record = {k:row[k] for k in ("site","tree","split")} | {"exit":returncode}
        if returncode == 0:
            result = read(outcome)
            require_hashes(result["evidence"])
            record.update(views=result["views"],receipt=str(outcome))
        observed.append(record)
        save(a.output/f"{site}_survey_result.json",record)
        tmp = a.output/"progress.next.json"
        save(tmp,dict(count=len(cases),observed=observed))
        tmp.replace(a.output/"progress.json")
        print(json.dumps(record),flush=True)
    counts = Counter((r["split"],r["views"]["stock"]["status"],r["views"]["wide"]["status"])
                     for r in observed if "views" in r)
    require_hashes(pins)
    save(a.output/"survey.json",dict(groups=[dict(split=s,stock=k,wide=w,cases=n) for (s,k,w),n in counts.items()],
         measured=sum(counts.values()),attempted=len(observed),observed=observed,inputs=pins))
    return sum(counts.values()) >= 8


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","provenance","bench","fixed-plugin","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    sys.exit(0 if survey(p.parse_args()) else 2)
