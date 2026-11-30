"""Try the loaded native arm chain at calibrated terrain parking hypotheses."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM, local_fruit, qualify
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_ground_parks import SCHEMA as GROUND
from .joint_stations import read, save
from .park_reach_search import Wood


def inspect_park(oracle, setup, site, park, side, angles):
    nominal, expected, short, long = park["models"]
    setup(site,nominal)
    base = qualify(oracle,angles)
    result = dict(park=park,estimated_base=nominal,measurement_gap_m=park["route_offset_m"],
                  terrain_based=True,**base)
    if base["state"] != "complete_chain_found":
        return result
    angle = base["angle"]
    setup(site,expected)
    median = oracle.check(*angle)
    result["median_forecast"] = dict(base=expected,**median)
    variants = (short,long)
    setup(site,variants[side])
    branch = oracle.check(*angle)
    perturbations = [dict(base=p,labels=None,reason="not part of this direction's ground admission") for p in variants]
    perturbations[side] = dict(base=variants[side],**branch)
    result["perturbations"] = perturbations
    result["perturbations_passing"] = int(branch["labels"]==[1]*4)
    if median["labels"] != [1]*4 or not result["perturbations_passing"]:
        result["state"] = "unresolved_at_expected_ground_pose"
    return result


def run(a):
    from .anchored_reach import planning_session

    source, input_coverage = a.proposal/"ground_park_hypotheses.json", a.proposal/"coverage.json"
    ground, cover, catalog = map(read,(source,input_coverage,a.catalogue))
    source_digest = fingerprints([source])
    if (ground["schema"]!=GROUND or cover["schema"]!=COVERAGE or
            any(cover["inputs"].get(k)!=v for k,v in source_digest.items())):
        raise ValueError("Use the original sealed terrain proposal and matched coverage")
    registered = {row["site"]:(row["tree"],row["socket_pose"]) for row in catalog["sites"]}
    locations = {r["site"]:r for r in cover["rows"]}
    if registered != {s:(r["tree"],r["socket_pose"]) for s,r in locations.items()}:
        raise ValueError("Do not move, replace or drop the original fruit")
    if [r["waypoint"] for r in cover["full_waypoints"]] != list(range(1,24)):
        raise ValueError("Use the exact registered original route")
    sites = ground["sites"] if not a.site else a.site
    if not sites or len(sites)!=len(set(sites)) or not set(sites)<=set(ground["sites"]):
        raise ValueError("Screen only distinct original sites in the sealed ground proposal")
    by_site = {r["site"]:r["atlas_parks"] for r in ground["rows"]}
    if any(not by_site[s] or locations[s]["parks"]!=by_site[s] for s in sites):
        raise ValueError("Ground parking hypothesis was changed outside the registration")
    side=ground["bias"]["perturbation"]
    if side not in (0,1):
        raise ValueError("Require a measured parking-bias direction")
    wood = Path(catalog["wood_cache"])
    signed=ground["inputs"]|cover["inputs"]|catalog["fingerprints"]|fingerprints([source,input_coverage,a.catalogue,wood,Path(__file__)])
    require_hashes(signed)
    forest=Wood(read(wood))
    a.output.mkdir(parents=True,exist_ok=False)
    protocol=a.output/"registration.json"
    save(protocol,dict(inputs=signed,sites=sites,site_park_budget=a.parks,angle_budget=a.angles,expected_side=side))
    actors={s for s in registered if s.startswith("harvest_apple_")} | set(sites)
    records, results = [],[]
    with planning_session(a.output,catalog) as oracle:
        def setup(site,base):
            xyz,faces=forest.near(base)
            nearby=local_fruit(catalog["sites"],site,base,actors)
            oracle.configure(base,xyz,faces.tolist(),nearby,site)

        for site in sites:
            proposed=by_site[site][:a.parks]
            details=[inspect_park(oracle,setup,site,p,side,a.angles) for p in proposed]
            passing=[r for r in details if r["state"]=="complete_chain_found"]
            row=dict(site=site,tree=registered[site][0],parks=details,passing=passing)
            results.append(row)
            stamp=a.output/f"station_{len(results):04d}.json"
            save(stamp,row)
            records.append(stamp)
            print(json.dumps(dict(site=site,passed=len(passing),states=Counter(r["state"] for r in details))),flush=True)
    require_hashes(signed)
    save(a.output/"arm_preflight.json",dict(schema=ARM,inputs=signed|fingerprints([protocol,*records]),
         results=results,actor_sites=sorted(actors),basis=GROUND,
         scope="Native planning at terrain-modeled vehicle poses only. Not actual parking, contact or harvest."))
    print(json.dumps(dict(sites=len(results),potentially_pickable=sum(bool(r["passing"]) for r in results))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    path=lambda value:Path(value).resolve()
    for key in ("proposal","catalogue","output"):
        p.add_argument("--"+key,type=path,required=True)
    p.add_argument("--site",action="append",default=[])
    p.add_argument("--parks",type=int,default=3)
    p.add_argument("--angles",type=int,default=12)
    a=p.parse_args()
    if not (1<=a.parks<=4 and 1<=a.angles<=24):
        p.error("Use bounded new park and approach checks")
    run(a)
