"""Separate proposed, selected, and actually measured apertures on two original scopes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..continuous_chunk import EXECUTE_STEPS, HORIZON
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


JAW = .008


def counts_for(bank,aperture):
    x = np.asarray(bank,dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(HORIZON,7) or not np.isfinite(x).all():
        raise ValueError("The raw native seven-field proposals are not an actual complete bank")
    first = (x[:,:EXECUTE_STEPS,6]<=JAW).any(axis=1)
    full = (x[:,:,6]<=JAW).any(axis=1)
    return Counter(raw_candidates=len(x), early_low=int(first.sum()),
                   only_late_low=int((full&~first).sum()), banks_with_low=int(first.any()),
                   measured_low=int(aperture<=JAW), banks=1),first,full


def replay(directory,terminal):
    counts = Counter()
    minima = dict(measured_mm=1000.,early_proposal_mm=1000.)
    rows, pins = [], fingerprints([terminal])
    for name in sorted(directory.glob("chunk_????_candidates.json")):
        stem = name.name.removesuffix("_candidates.json")
        stored,record,packet = (directory/f for f in (name.name,stem+".json",stem+".npz"))
        ledger,decision = map(read,(stored,record))
        chosen = ledger["selected"]
        x = np.asarray(ledger["actions_before_dispatch"],dtype=float)
        with np.load(packet,allow_pickle=False) as f:
            stamp, aperture = int(f["sampled_ns"]),float(f["measured"][7])
        if stamp!=ledger["joint_observation"]["stamp_ns"] or stamp!=decision["stamp_ns"] or ledger["count"]!=len(x):
            raise ValueError("Motion selection and measured feedback must correspond to this actual camera time")
        tally, early, late = counts_for(x,aperture)
        was = bool(decision.get("issued") and decision.get("finished"))
        tally["physical_publications"] = int(was)
        if was:
            segments = decision["execution"]["segments"]
            if not isinstance(segments,list):
                raise ValueError("Expected the exact retimed native segment list")
            n = len(segments)
            if (type(chosen) is not int or not 1<=n<=EXECUTE_STEPS or
                    not np.array_equal(x[chosen],np.asarray(decision["actions"]))):
                raise ValueError("The selected raw action did not match the originally issued native packet")
            tally["issued_prefix_low"] = int((x[chosen,:n,6]<=JAW).any())
        else:
            tally["no_publication"] = 1
        minima["measured_mm"] = min(minima["measured_mm"],aperture*1000.)
        minima["early_proposal_mm"] = min(minima["early_proposal_mm"],1000.*float(x[:,:EXECUTE_STEPS,6].min()))
        counts.update(tally)
        rows.append(dict(stamp_ns=stamp,source=str(stored),planned_early_low=int(early.sum()),
                         planned_whole_low=int(late.sum()),measured_gap_mm=1000.*aperture,issued=was))
        pins |= fingerprints([stored,record,packet])
    if not rows:
        raise ValueError("A terminal research archive is required for this comparison")
    return dict(counts=dict(counts),minimum=minima,frames=rows),pins


def run(a):
    recovered = {}
    pins = fingerprints([a.alignment,Path(__file__)])
    verified = read(a.alignment)
    one, = (r for r in verified["comparisons"] if r["run"]==str(a.driven))
    directory = a.driven/"episodes"/verified["site"]
    terminal = directory/"route_stop_result.json"
    actual, audited = replay(directory,terminal)
    if actual["counts"]["physical_publications"]!=one["issued"]:
        raise ValueError("The public driven actuator evidence is not identical to the approved prior comparison")
    recovered["driven_held"] = actual
    pins |= verified["inputs"]|audited
    for stem in sorted(a.parked.glob("background_*")):
        route = stem/"native_joint_lineage.json"
        if not route.is_file():
            continue
        parked = read(route)
        today, actual_pins = replay(stem,route)
        if today["counts"]["physical_publications"]!=parked["finished"]:
            raise ValueError("Unexpected disappearance of a parked native-control receipt")
        recovered[stem.name] = today
        pins |= parked["inputs"]|actual_pins
    if len(recovered)<4:
        raise ValueError("Need at least three terminal parked recordings to distinguish a distribution difference")
    require_hashes(pins)
    save(a.output,dict(records=recovered,inputs=pins,
         scope="Actual raw, issued-prefix and measured aperture counts in fixed records. A proposed low aperture is not physical contact."))
    print(json.dumps({k:{x:y for x,y in v.items() if x!="frames"} for k,v in recovered.items()}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parked","alignment","driven","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
