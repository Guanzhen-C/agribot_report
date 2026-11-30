"""Admit complete multi-tree teacher corrections after real current-policy visits."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from . import export_visited_harvest_training as exporter
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def prepare(args):
    actor = read(args.fit)["results"][TCP_AND_JOINTS]
    pins = {actor["weights"]: actor["weights_sha256"]} | fingerprints([args.fit, Path(__file__)])
    paths, sites, roles, missed = [], {}, {}, []
    for root in args.collection:
        registry, summary = root/"protocol.json", root/"summary.json"
        if not registry.is_file() or not summary.is_file():
            missed.append(str(root))
            continue
        living, finished = read(registry), read(summary)
        sources = living["inputs"] | fingerprints([registry,summary])
        if any(sources[k] != pins[k] for k in pins.keys() & sources.keys()):
            raise ValueError("Cannot mix different versions of the original scene or data")
        pins |= sources
        outcomes = [r for r in finished["results"] if r["proof"] and r["returncode"] == 0]
        if len(outcomes) != finished["verified"]:
            raise ValueError("Conflicting teacher generation receipts")
        for result in outcomes:
            path = Path(result["proof"]).resolve()
            case, = [r for r in living["tasks"] if r["key"] == path.parent.name]
            if path != root/"trials"/case["key"]/"verified_visited_to_tray.json" or path in paths:
                raise ValueError("Every result must be its own complete teacher recording")
            proof = read(path)
            archive = Path(case["from_archive"]).parent/"protocol.json"
            replay = read(archive)
            if (proof["site"] != case["site"] or proof["tree"] != case["tree"] or
                    replay["site"] != case["site"] or replay["checkpoint"] != actor["weights"] or
                    replay["inputs"].get(actor["weights"]) != actor["weights_sha256"] or
                    len(proof["tray_witnesses"]) != 5):
                raise ValueError("Require verified whole custody after the exact latest VLA visits the seed")
            paths.append(path)
            sites[case["tree"]] = case["site"]
            role = case["correction_role"]
            roles[role] = roles.get(role,0)+1
            pins |= fingerprints([path,archive])
    if len(sites) < 2:
        raise ValueError(f"Learning requires successful current-policy handoffs on at least two trees: {sites}")
    require_hashes(pins)
    return paths, sites, roles, missed, pins


def run(a):
    proof, sites, roles, missing, pins = prepare(a)
    exporter.build(SimpleNamespace(proof=proof, manifest=a.manifest, urdf=a.urdf, output=a.output))
    artifact = a.output/"dataset.json"
    dataset = read(artifact)
    if dataset["trees"].get("approach_recovery",0) < 2 or dataset["counts"].get("approach_recovery",0) < 80:
        raise ValueError("Require causal early recovery commands from multiple current-policy training trees")
    pins |= fingerprints([artifact])
    require_hashes(pins)
    result = dict(approved=True, dataset=str(artifact), trees=sites, roles=roles, unavailable_collections=missing,
                  original_label_counts=dataset["counts"], inputs=pins)
    save(a.output/"multi_tree_admission.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="inputs"}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","urdf","fit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--collection",type=lambda s:Path(s).resolve(),action="append",required=True)
    run(p.parse_args())
