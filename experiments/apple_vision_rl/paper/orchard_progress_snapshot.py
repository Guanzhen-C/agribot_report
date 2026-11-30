"""Keep original route, stationary physical supervision and VLA execution proof separate."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-evidence-progress-v1"


def stationary(root):
    for status in sorted((root/"results").glob("*.json")):
        try:
            row = read(status)
        except json.JSONDecodeError:
            # A live campaign creates its receipt after the child has exited.
            continue
        if not row["verified"]:
            continue
        proof = Path(row["verified"])
        if row["exit"] != 0 or proof.parent.parent.parent != root:
            raise ValueError("Only terminal native physical receipts owned by this campaign may count")
        evidence = read(proof)
        if evidence["schema"] != "original-orchard-independent-stow-to-box-v1" or evidence["complete_route"]:
            raise ValueError("Do not reclassify a stationary example as a complete route")
        require_hashes(evidence["signed"])
        yield evidence["site"], dict(proof=str(proof),windows=evidence["windows"],tree=evidence["tree"])


def run(ledger_path, coverage_path, campaigns, proof_paths, pending, vla, out):
    ledger, coverage = read(ledger_path), read(coverage_path)
    cores = fingerprints([ledger_path,coverage_path,Path(__file__),*proof_paths,*pending,*vla])
    sites = {r["site"]:r for r in coverage["rows"]}
    if ([r["waypoint"] for r in coverage["full_waypoints"]] != list(range(1,24)) or
        sites.keys()!=ledger["sites"].keys() or len(sites)!=len(coverage["rows"])):
        raise ValueError("The evidence must include the unchanged original orchard and all 23 ordered points")
    native = defaultdict(list)
    for path in proof_paths:
        doc = read(path)
        require_hashes(doc["inputs"])
        if len(doc["tray_witnesses"])!=5 or path.name!="physical_carry_verified.json":
            raise ValueError("Use a verified original physical carry, not planning intent")
        site = doc["site"]
        native[site].append(dict(proof=str(path),tree=sites[site]["tree"],windows=None))
    for root in campaigns:
        for site,row in stationary(root):
            if row["tree"] != sites[site]["tree"]:
                raise ValueError("Original orchard tree identifier mismatch")
            native[site].append(row)
    completed_tasks = {entry["proof"] for rows in native.values() for entry in rows}
    if sum(map(len,native.values()))!=len(completed_tasks):
        raise ValueError("A physically completed receipt was counted more than once")
    plans = defaultdict(list)
    for path in pending:
        data = read(path)
        require_hashes(data["inputs"])
        for proposal in data["tasks"]:
            site = proposal["site"]
            if site not in sites or proposal["tree"]!=sites[site]["tree"]:
                raise ValueError("New path verification cannot add a different orchard fruit")
            plans[site].append(dict(protocol=str(path),key=proposal["key"],park=proposal["park"]))
    runtime = defaultdict(list)
    for path in vla:
        data = read(path)
        protocol = path.with_name("protocol.json")
        frozen = read(protocol)
        require_hashes(frozen["inputs"])
        cores.update(fingerprints([protocol]))
        runtime[frozen["site"]].append(dict(evidence=str(path),status=data["status"],issued=data["issued_chunks"],
                                            rejected=data["rejected_chunks"]))

    counts = Counter()
    results = {}
    for site,row in sites.items():
        prev = ledger["sites"][site]
        if prev["tree"]!=row["tree"]:
            raise ValueError("Source identity is not stable across physical and route ledgers")
        record = dict(tree=row["tree"],stock_parking_state=row["state"],stationary_native=native[site],
            qualifying_park_proposals=plans[site],whole_route_demonstrations=len(prev["full_route"]),
            partial_route_excluded=len(prev["partial"]),model_trials=runtime[site])
        results[site]=record
        counts["stock_original_fruit"]+=1
        counts["parked_native_unique"]+=bool(native[site])
        counts["parked_native_episodes"]+=len(native[site])
        counts["whole_route_unique"]+=bool(prev["full_route"])
        counts["whole_route_demonstrations"]+=len(prev["full_route"])
        counts["partial_route_excluded"]+=len(prev["partial"])
        counts["neither_success_verified"]+=not (native[site] or prev["full_route"])
        counts["registered_plan_without_success"]+=bool(plans[site] and not (native[site] or prev["full_route"]))
        counts["actual_model_trials"]+=len(runtime[site])
    cores.update(fingerprints(Path(p) for p in completed_tasks))
    require_hashes(cores)
    scope = "Missing or rejected samples are unresolved, never proof that an original fruit cannot be harvested."
    save(out,dict(schema=SCHEMA,inputs=cores,summary=dict(counts),stock_waypoints=coverage["full_waypoints"],sites=results,scope=scope))
    print(json.dumps(dict(counts),allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    path=lambda s:Path(s).resolve()
    for f in ("ledger","coverage","output"):
        p.add_argument("--"+f,type=path,required=True)
    for f in ("campaign","parked-proof","pending","vla"):
        p.add_argument("--"+f,type=path,action="append",default=[])
    a=p.parse_args()
    run(a.ledger,a.coverage,a.campaign,a.parked_proof,a.pending,a.vla,a.output)
