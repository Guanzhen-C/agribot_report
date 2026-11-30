"""Requalify the stock route after a last optional stop blocks the mandatory finish."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import full_orchard_selective_ingress as ingress
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import load_plan
from .joint_stations import save


def qualify_with_return(spec, check_stop, check_finish, qualify):
    removed, trials = {}, []
    while True:
        live = [row | {"harvest": None} if row["harvest"] and tuple(row["harvest"]["sites"]) in removed
                else row for row in spec["legs"]]
        legs, choices, finish = qualify(spec | {"legs": live}, check_stop, check_finish)
        latest = [row for row in choices if row["admitted"]]
        if legs is not None or not latest or finish is None or finish["native"]["accepted"]:
            return legs, [*choices, *removed.values()], finish, trials
        blocker = latest[-1]
        sites = tuple(blocker["sites"])
        trials.append(dict(deferred=list(sites),failed_native_return=finish,
                           previously_admitted=[x["sites"] for x in latest]))
        if sites in removed:
            raise RuntimeError("Return repair made no progress")
        removed[sites] = blocker | dict(admitted=False,reason="native_return_to_mandatory_waypoints_failed")


def run(campaign,source,out):
    spec,_=load_plan(source,allow_unloading=True)
    signed=spec["inputs"]|fingerprints([source,Path(__file__),Path(ingress.__file__)])
    require_hashes(signed)
    registered=out.with_name(out.name+"_repair_input.json")
    save(registered,spec | dict(inputs=signed))
    original=ingress.qualify_legs
    decisions=[]

    def qualify(spec,check_stop,check_finish):
        legs,choices,finish,history=qualify_with_return(spec,check_stop,check_finish,original)
        decisions.extend(history)
        return legs,choices,finish

    with patch.object(ingress,"qualify_legs",qualify):
        passed=ingress.run(campaign,registered,out)
    receipt=out/"ingress_preflight.json"
    signed|=fingerprints([receipt,registered])
    require_hashes(signed)
    save(out/"return_repairs.json",dict(inputs=signed,trials=decisions,admitted=passed,
                                       scope="Only the last blocking optional station is deferred after each failed return."))
    return passed


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("campaign","source","output"):
        p.add_argument("--"+field,type=lambda x:Path(x).resolve(),required=True)
    a=p.parse_args()
    if not run(a.campaign,a.source,a.output):
        raise SystemExit(1)
