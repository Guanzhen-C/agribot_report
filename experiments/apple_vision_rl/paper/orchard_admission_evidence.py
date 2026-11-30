"""Replay every frozen mounted cue and count camera/arm admission separately."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save


def audit(root,output):
    from .broad_wrist_cohort import visible_prompt
    from .mobile_harvest_search import canopy_point

    p = root/"native_view_admission"
    files = [p/s for s in ("fixed_alternatives.json","front/all_captures.json","admission.json")]
    files.extend([root/"native_census/mechanics.json",root/"native_primary/verified.json",
                  root/"native_secondary/verified.json"])
    cfg,images,cert,mechanics,primary,secondary = (read(f) for f in files)
    ledger = fingerprints([*files,Path(__file__)])
    for o in (cfg,images,cert,mechanics,primary,secondary):
        ledger |= o["inputs"]
    require_hashes(ledger)
    source = Path(cfg["source"])/"census.json"
    census = read(source)
    cat = read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    catalog = {s["site"]:s for s in cat["sites"]}
    ledger |= fingerprints([source,Path(cfg["catalogue"])])
    counts = Counter()
    visits = []
    for conf,f,r in zip(cfg["rows"],images["rows"],cert["rows"],strict=True):
        t = conf["tree"]
        if t!=f["tree"] or t!=r["tree"]:
            raise ValueError("Original tree order differs from the qualification order")
        for row,view,proof in zip(conf["candidates"],f["captures"],r["attempts"],strict=True):
            key = row["site"],row["rank"]
            site,rank = key
            if key!=(view["site"],view["rank"]) or key!=(proof["site"],proof["rank"]):
                raise ValueError("Missing or reordered original candidate")
            status = view["status"]
            count = proof.get("actions")
            counts[status] += 1
            if status!="capture_incomplete":
                path = Path(view["front_path"])
                if view["front_sha256"]!=file_hash(path):
                    raise ValueError("Independent front capture signature mismatch")
                with np.load(path,allow_pickle=False) as x:
                    if (int(x["rgb_stamp_ns"])<=0 or abs(int(x["rgb_stamp_ns"])-int(x["depth_stamp_ns"]))>1_000_000 or
                            not np.allclose(x["measured_base"],view["base"],rtol=0,atol=1e-8)):
                        raise ValueError("Front exposure does not match the frozen parked sample")
                    cue = visible_prompt(x["rgb"],x["depth_m"],x["camera_in_base"],float(x["fov"]),
                                         canopy_point(catalog[site],x["measured_base"]))
                if (cue is not None)!=(status=="captured") or (cue is not None and
                        (list(cue[0])!=view["pixel"] or not np.allclose(cue[1],view["cue"],rtol=0,atol=1e-7))):
                    raise ValueError("Mounted prompt could not be independently reproduced")
            if count is not None:
                record = read(Path(proof["proof"]))
                if (record["site"]!=site or record["tree"]!=t or record["stations"]!=[row["station"]] or
                        count!=(len(record["selected"]["actions"]) if record["selected"] else 0)):
                    raise ValueError("Mechanical action count differs from the recorded plan receipts")
            visits.append(dict(tree=t,fruit=site,rank=rank,capture=status,actions=count,
                               status=proof["status"],front_raw=view.get("front_path"),arm_raw=proof.get("proof")))
    report = dict(trees=len(census["rows"]),fruits=sum(len(r["fruits"]) for r in census["rows"]),
                  exact_routes=len(visits),trees_with_routes=sum(bool(r["candidates"]) for r in cfg["rows"]),
                  fruits_with_routes=len({r["fruit"] for r in visits}),camera_counts=dict(counts),
                  camera_visible_trees=len({r["tree"] for r in visits if r["capture"]=="captured"}),
                  primary_two_action=[r["tree"] for r in mechanics["records"] if r.get("selected")],
                  primary_pairs=sum(r["final_status"]=="scheduled" for r in primary["registered"]),
                  mechanical_action_counts=dict(Counter(r["actions"] for r in visits if r["actions"] is not None)),
                  secondary_pairs=sum(r["final_status"]=="scheduled" for r in secondary["registered"]),
                  visits=visits,inputs=ledger,
                  scope="Two records over the same 28 frozen trees, not two independent cohorts or full harvest rates.")
    save(output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("visits","inputs")}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--output",type=lambda x:Path(x).resolve(),required=True)
    a = p.parse_args()
    audit(a.root,a.output)
