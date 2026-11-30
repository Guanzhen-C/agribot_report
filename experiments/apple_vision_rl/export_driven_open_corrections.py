"""Admit whole-task corrective demonstrations from the latest driven VLA failures."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import export_visited_harvest_training as exporter
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


# Keep the offline learner independent of the ROS runtime used by registration.
SCHEMA = "original-driven-measured-open-approach-errors-v1"


def run(a):
    actor = read(a.fit)["results"][TCP_AND_JOINTS]
    manifest = read(a.manifest)["rows"]
    held = {r["tree"] for r in manifest if r["split"] != "train"}
    train = {(r["site"],r["tree"]) for r in manifest if r["split"] == "train"}
    pins = fingerprints([a.fit,a.manifest,a.urdf,Path(__file__)]) | {actor["weights"]:actor["weights_sha256"]}
    paths, sites, roles = [],{},Counter()
    for folder in a.collection:
        registry, summary = folder/"protocol.json", folder/"summary.json"
        course, finished = read(registry),read(summary)
        if course.get("driven_open_approach") != SCHEMA or course["intervention_is_training_only"] is not False:
            raise ValueError("Require exact measured, non-perturbed native VLA starting states")
        completed = [r for r in finished["results"] if r["returncode"]==0 and r["proof"]]
        if len(completed)!=finished["verified"]:
            raise ValueError("Inconsistent physical teacher result")
        for row in completed:
            proof = Path(row["proof"])
            task, = [t for t in course["tasks"] if t["key"]==proof.parent.name]
            origin = Path(task["capture_root"])
            f = origin/"driven_training_feedback.json"
            c = origin/"capture_protocol.json"
            v = origin/"verified_route_vla.json"
            pick,feedback,protocol,decision = map(read,(proof,f,c,v))
            signed = fingerprints([registry,summary,proof,f,c,v])
            if (proof != folder/"trials"/task["key"]/"verified_visited_to_tray.json" or proof in paths or
                    (task["site"],task["tree"]) not in train or task["tree"] in held or
                    (task["site"],task["tree"]) != (pick["site"],pick["tree"]) or len(pick["tray_witnesses"])!=5 or
                    protocol["input_coordinates"] is not False or decision["requested_sites"]!=[task["site"]] or
                    decision["inputs"].get(str(c))!=signed[str(c)] or
                    decision["inputs"].get(str(a.fit))!=pins[str(a.fit)] or
                    decision["inputs"].get(actor["weights"])!=actor["weights_sha256"] or
                    course["inputs"].get(str(f))!=signed[str(f)] or feedback["result"]["status"]!="incomplete"):
                raise ValueError("Only whole same-fruit results from the exact latest driven action policy are allowed")
            for group in (course["inputs"],pick["signed"],decision["inputs"],signed):
                if any(pins[k]!=group[k] for k in pins.keys() & group.keys()):
                    raise ValueError("Conflicting provenance for the same measured physical demonstration")
                pins |= group
            paths.append(proof)
            sites[task["tree"]] = task["site"]
            roles[task["correction_role"]] += 1
    if len(sites)<2:
        raise ValueError("One physically corrective tree is useful evidence, not an independent multi-tree course")
    require_hashes(pins)
    args = argparse.Namespace(proof=paths,manifest=a.manifest,urdf=a.urdf,output=a.output)
    exporter.build(args)
    dataset = a.output/"dataset.json"
    task = read(dataset)
    phases = {"approach_recovery","close","twist","carry","open","return"}
    if (set(task["counts"]) != phases or task["trees"]["approach_recovery"]<2 or
            task["counts"]["approach_recovery"]<80):
        raise ValueError("Complete teaching requires all six phases and measured approach on multiple trees")
    decisions = dict(approved=True,dataset=str(dataset),trees=sites,roles=roles,original_label_counts=task["counts"])
    save(a.output/"multi_tree_admission.json",decisions | dict(inputs=pins | fingerprints([dataset]),
         scope="Only the training-only physical teacher's full episodes. No recorded target or expert supplied to VLA inference."))
    print(json.dumps(decisions),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit","manifest","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--collection",type=lambda s:Path(s).resolve(),action="append",required=True)
    run(p.parse_args())
