"""Check a direction-diverse search at a failed original-orchard stop."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

from . import native_orchard_identity_transfer as transfer, native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-direction-budget-diagnostic-v158"
PREFIX = ((0.,0.),(.6,-.2),(-.6,-.2),(1.2,-.2),(-1.2,-.2))


def diverse_first(options):
    by_angle = {tuple(o[:2]):o for o in options}
    if len(by_angle) != len(options) or any(angle not in by_angle for angle in PREFIX):
        raise ValueError("Unexpected original approach direction roster")
    return [by_angle[key] for key in PREFIX]+[o for o in options if tuple(o[:2]) not in PREFIX]


def stopped_base(root, events):
    obs = native.event(events,"task_policy_step",step=0)["overview_stamp_ns"]*1e-9
    with (root/"nav_truth.jsonl").open() as stream:
        row = min(map(json.loads,stream), key=lambda r: abs(r["sim_time_sec"]-obs))
    if row["permitted"] or abs(row["sim_time_sec"]-obs) > .12:
        raise ValueError("Selection needs a witnessed stopped pose")
    return row["pose"]


def diagnostic(survey, reference, out):
    from agribot_hil_apple import harvest

    spec, failure = (reference/n for n in ("protocol.json","failure.json"))
    old, veto = read(spec), read(failure)
    require_hashes(old["inputs"]|veto["inputs"])
    old_trial = reference/"episode/trial"
    previous = read(old_trial/"harvest.json")
    identity = old["case"]["target"]
    original = native.event(previous["events"],"candidate_checked",model=identity)
    if (old["schema"] != transfer.SCHEMA or veto["passed"] or original["status"] != "skipped" or
            not any("geometric_code=1" in x["reason"] for x in original["attempts"]) or
            not any("Collision-free IK" in x["reason"] for x in original["attempts"])):
        raise ValueError("Reference must be a failed original stop with observable collision-limited directions")
    if str(survey/"verified_view_survey.json") not in old["inputs"]:
        raise ValueError("Re-drive precisely the same registered stop and identities")
    before_base = stopped_base(old_trial,previous["events"])
    out.mkdir(parents=True,exist_ok=False)
    plan, menus = out/"protocol.json", out/"dispatched_menu.json"
    save(plan,dict(schema=SCHEMA, case=old["case"], previous=str(reference), prefix=PREFIX,
                   inputs=old["inputs"] | veto["inputs"] | fingerprints([spec,failure,Path(__file__),
                          Path(harvest.__file__),old_trial/"nav_truth.jsonl"]),
                   scope="Exploratory same-station diagnostic. Exact original pose options and feasible motion "
                         "checks; only ordering under the stock time budget can change."))
    stock = harvest.approach_options

    def reordered(target, shoulder, stem):
        default = list(stock(target,shoulder,stem))
        order = diverse_first(default)
        save(menus,dict(stock=[o[:2] for o in default],diverse=[o[:2] for o in order],
                        goal=target.tolist(), shoulder=shoulder.tolist(), stem=stem.tolist()))
        return iter(order)

    fresh = out/"comparison"
    with patch.object(harvest,"approach_options",reordered):
        try:
            transfer.run(survey,fresh,old["index"])
        except Exception:
            if not (fresh/"failure.json").is_file():
                raise
    if read(fresh/"protocol.json")["case"] != old["case"]:
        raise ValueError("Original and diagnostic pickup requests differ")
    trial = fresh/"episode/trial"
    actual = read(trial/"harvest.json")
    attempted = [[e["azimuth_rad"],e["elevation_rad"]] for e in actual["events"] if
                 e["event"] == "candidate_search_progress" and e["model"] == identity]
    if menus.is_file() and attempted != read(menus)["diverse"][:len(attempted)]:
        raise ValueError("Runtime did not use the registered direction order")
    selection = [e for e in actual["events"] if e["event"] == "native_heldout_identity_confirmed"]
    live_base = stopped_base(trial,actual["events"]) if selection else None
    receipt = fresh/"verified_heldout_fruit.json"
    files = [plan,trial/"harvest.json",trial/"nav_truth.jsonl",fresh/"protocol.json",
             *(p for p in (receipt,menus,fresh/"failure.json") if p.is_file())]
    passed = receipt.is_file() and read(receipt)["passed"]
    verdict = dict(schema=SCHEMA, passed=passed, target=identity, before_base=before_base, live_base=live_base,
                   xy_difference_m=math.dist(before_base[:2],live_base[:2]) if live_base else None,
                   checked_directions=attempted, candidate_search=actual["candidates"], failure=actual.get("error"),
                   accepted=([e["action"] for e in actual["events"] if e["event"]=="task_action_executed"]),
                   scope="Two original-orchard cold starts with different measured stops. Cannot isolate an effect "
                         "of ordering on success or claim a learned effect.", inputs=fingerprints(files))
    save(out/"verified_direction_diagnostic.json",verdict)
    print(json.dumps({k:v for k,v in verdict.items() if k not in ("candidate_search","inputs")}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("survey","reference","output"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    args = parser.parse_args()
    diagnostic(args.survey,args.reference,args.output)
