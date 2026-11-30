"""Keep physical annotations in local provenance, outside the learner's row schema."""

import argparse
import json
from pathlib import Path

from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .train_coordinate_free_orchard import Portable


KEYS = {"site","tree","split","stage","scope","tape","time_ns"}


def run(a):
    source,provenance = a.data/"manifest.json",a.data/"panorama_admission.json"
    doc,admission,labels = read(source),read(provenance),read(a.labels)
    if Path(labels["source_manifest"])!=source or not labels.get("jaw_release_projection"):
        raise ValueError("The independently verified jaw labels must match this exact data revision")
    receipts = {r["recording"]:r for r in admission["added_recordings"]}
    pins = labels["inputs"]|admission["inputs"]|fingerprints([Path(__file__),source,provenance,a.labels])
    pins |= {str(a.data/name):sha for name,sha in doc["bundles"].items()}
    require_hashes(pins)
    records,scopes = [],{}
    for row in doc["rows"]:
        if set(row)==KEYS:
            records.append(row)
            continue
        if set(row)!=KEYS|{"physical_scope"} or row["scope"]!=SCOPE or row["split"]!="train":
            raise ValueError("Unexpected real scene metadata cannot enter the learner corpus")
        prior = receipts[row["tape"]]
        physical = row["physical_scope"]
        if (prior["physical_scope"]!=physical or prior["tree"]!=row["tree"] or prior["site"]!=row["site"]
                or physical not in ("complete","pretransfer_only")
                or physical=="pretransfer_only" and row["stage"] in ("carry","open","return")):
            raise ValueError("A partial capture cannot supervise unverified physical actions")
        scopes[row["tape"]] = physical
        records.append({k:v for k,v in row.items() if k in KEYS})
    a.out.mkdir(parents=True,exist_ok=False)
    for name in ("actions.npz","camera_jpeg.bin"):
        (a.out/name).hardlink_to(a.data/name)
    portable = a.out/source.name
    save(portable,doc|dict(rows=records))
    reader = Portable(a.out,checked=True)
    reader.rgb.close()
    reader.stream.close()
    save(a.out/a.labels.name,labels|dict(source_manifest=str(portable),inputs=pins|fingerprints([portable])))
    save(a.out/"local_physical_provenance.json",dict(inputs=pins,training_tape_scope=scopes,
         learner_contains_scene_target_fields=False))
    print(json.dumps(dict(windows=len(records),verified_physical_annotation_tapes=len(scopes),
                          playbook="same learner schema and byte-identical camera and action data")),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","out"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
