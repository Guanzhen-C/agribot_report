"""Seal new test geometry and target assignments before further development."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_geometry_benchmark import layout


SCHEMA = "reserved-confirmation-layouts-v61"
SEED = 2026112161
LAYOUTS = (("central_leader",548191,30_000,.28),("open_v",689237,40_000,-.31))
ROLES = ("original_vla","fixed_retreat","first_depth_geometry","learned")
STRATA = ("unmodified_canopy","physical_twig_stress")


def order(index):
    # Balanced first position within each set of four and reversed on the second park.
    index %= len(ROLES)
    return ROLES[index:]+ROLES[:index]


def nominate(records,seed):
    sorted_rows = sorted(records,key=lambda r:digest(SEED,seed,r["tree"]))
    results = []
    for i,r in enumerate(sorted_rows):
        tree = r["tree"]
        fruit = min(r["sites"],key=lambda s:digest(seed,tree,"primary",s))
        roles = order(i)
        results.append(dict(tree=tree,target=fruit,other_fruits=sorted(set(r["sites"])-{fruit}),
             route_seed=digest(SEED,tree,"parks"),planned_pose_count=2,
             role_order=[roles,roles[::-1]],status="geometry_only_not_screened",
             strata=STRATA if int(digest(SEED,tree,"strata"),16)%2 else STRATA[::-1]))
    return results


def freeze(discovery,map_protocol,fit_split,out):
    cfg,mp,split = [read(q) for q in (discovery,map_protocol,fit_split)]
    original_path = Path(cfg["catalogue"])
    native = read(original_path)
    seen = {r["tree"] for r in native["sites"]}|set(sum(split["partitions"].values(),[]))
    signed = (cfg["inputs"]|split["inputs"]|native["fingerprints"]|fingerprints(
              [Path(__file__),discovery,map_protocol,fit_split,original_path]))
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    rows,layouts = [],[]
    for spec in LAYOUTS:
        label,seed,_,_ = spec
        reg = layout(out/label,native,mp,signed,spec)
        r = read(reg)
        choices = nominate(r["tree_rows"],seed)
        current = {c["tree"] for c in choices}
        if len(current)!=len(choices) or seen&current or r["policy_outcomes_observed"]:
            raise ValueError("Use independent, unexecuted tree instances with no development overlap")
        seen |= current
        rows.extend(c|dict(layout=label) for c in choices)
        signed |= r["inputs"]|fingerprints([reg])
        layouts.append(str(reg))
    require_hashes(signed)
    save(out/"cohort.json",dict(schema=SCHEMA,inputs=signed,layouts=layouts,rows=rows,
         primary="Correct fruit removed by its stem, deposited, stowed and retained after observed loaded departure",
         denominator="All locked targets, including unseen or ineligible parks; count uncertainty by tree",
         parks="No outcomes used to nominate two distinct actual park poses per tree; keep unavailable poses in ledger",
         pairing="Reset the same scenario and fruit for every comparator; use shared exact motion and time guards",
         scope="Geometry and case order only; no test runs, eligibility, weight lock or evidence of efficacy"))
    print(json.dumps(dict(layouts=len(layouts),primary_targets=len(rows),fruit=sum(1+len(r["other_fruits"]) for r in rows))),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("discovery","map","fit-split","output"):
        parser.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = parser.parse_args()
    freeze(a.discovery,a.map,a.fit_split,a.output)
