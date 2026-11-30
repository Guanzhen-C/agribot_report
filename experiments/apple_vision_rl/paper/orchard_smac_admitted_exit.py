"""Nominate the best terrain-ranked exit accepted by the native planner."""

import argparse
import json
import math
from pathlib import Path

from . import orchard_support_reroute as reroute
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_routes import arc, change
from .joint_stations import read, save
from .orchard_support_departure import STEP_M


SCHEMA = "registered-smac-admitted-loaded-exit-v1"


def freeze(previous, output):
    prior = previous/"alternate_exit"
    failed = prior/"new_exit.json"
    screened = previous/"planner_preflight/comparison.json"
    old, plan = read(failed),read(screened)
    require_hashes(old["inputs"]|plan["inputs"])
    legal = {r["index"] for r in plan["results"] if r["qualified"] and r["index"] is not None}
    if old["selected"]["index"] in legal:
        raise ValueError("The planning replay did not reproduce the original failure")
    # The alternative library and tie-breaking order are kept. Only native admissibility changes.
    eligible = [r for r in old["rows"] if r["index"] in legal]
    chosen = min(eligible,key=lambda r:(*r["support_cost"],abs(r["curvature"]),r["index"]))
    tree_id = f"tree_{old['tree']:03d}"
    origin = prior/tree_id/"learned"
    comparison, case = read(prior/"comparison.json"),read(origin/"trial.json")
    origins = prior/"route"
    guard, center, motion, routes = [read(origins/key) for key in ("guarded.json","centering.json","plan.json","routes.json")]
    require_hashes(comparison["inputs"]|case["inputs"]|guard["inputs"]|center["inputs"]|motion["inputs"]|routes["inputs"])
    route, = routes["rows"]
    old_edge = route["egress"]["selected"]
    length = old_edge["arc_length_m"]
    landing = chosen["end"]
    samples = math.ceil(length/min(.014,STEP_M))
    way = [arc(route["park"],chosen["curvature"],length*i/samples) for i in range(samples+1)]
    if math.dist(way[-1],landing)>1e-9 or not any(
            r["index"]==chosen["index"] and r["goals"][-1]==landing for r in plan["results"]):
        raise ValueError("Endpoint differs from the original planner query")
    way[-1] = landing
    edge = dict(path=way,curvature_m_inv=chosen["curvature"],arc_length_m=length)

    output.mkdir(exist_ok=False,parents=True)
    sign = fingerprints([Path(__file__),failed,screened,prior/"comparison.json",origin/"trial.json",
                          *[origins/key for key in ("guarded.json","centering.json","plan.json","routes.json")]])
    p = output/"new_exit.json"
    save(p,dict(schema=SCHEMA,inputs=sign|chosen["map"],selected=chosen,tree=old["tree"],site=old["site"],
                scope="Post-diagnostic alternative exit. Same fruit and park; choose among paths checked by the native "
                      "planner from all four observed starts. Native planning and full task acceptance still rerun."))
    bundle = output/"route"
    bundle.mkdir()
    files = {key:bundle/f"{key}.json" for key in ("routes","plan","centering","guarded")}
    sign |= fingerprints([p])
    save(files["routes"],routes|dict(inputs=routes["inputs"]|sign,rows=[route|dict(egress=dict(selected=edge))]))
    tag, = motion["routes"]
    template = motion["routes"][tag]
    cli = list(template["argv"])
    change(cli,"exit",3,landing)
    sign |= fingerprints([files["routes"]])
    save(files["plan"],motion|dict(inputs=motion["inputs"]|sign,routes={tag:template|dict(argv=cli)}))
    sign |= fingerprints([files["plan"]])
    save(files["centering"],center|dict(inputs=center["inputs"]|sign,plan=str(files["plan"])))
    sign |= fingerprints([files["centering"]])
    save(files["guarded"],guard|dict(inputs=guard["inputs"]|sign,
           centering=str(files["centering"]),screening=str(files["routes"])))
    sign |= fingerprints([files["guarded"]])
    target = output/tree_id/"learned"
    target.mkdir(parents=True)
    cfg = output/"comparison.json"
    save(cfg,comparison|dict(inputs=comparison["inputs"]|sign,planner_admitted=SCHEMA,scope=read(p)["scope"]))
    cohort = target/"cohort.json"
    save(cohort,read(origin/"cohort.json"))
    trial, = case["trials"]
    f = files["guarded"]
    save(target/"trial.json",case|dict(inputs=case["inputs"]|sign|fingerprints([cfg,cohort]),
         trials=[trial|dict(guard=str(f),guard_sha256=file_hash(f))]))
    print(json.dumps(dict(qualified=len(eligible),selected=chosen["index"],curvature=chosen["curvature"],
                          max_warp_rad=chosen["support_cost"][0],goal=landing)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--previous",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.action=="freeze" and a.previous:
        freeze(a.previous,a.root)
    elif a.action=="batch":
        reroute.batch(a.root)
    else:
        p.error("Supply the signed native preflight")


if __name__=="__main__":
    main()
