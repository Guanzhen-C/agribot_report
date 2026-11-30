"""Preserve actual continuous actions during admission of previously uncollected original fruit."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from ..continuous_dataset import audit_recording, read_windows
from . import full_orchard_collect as collect, full_orchard_guarded_frontier as guarded
from . import full_orchard_empty_tray_batch as empty
from . import full_orchard_terminal_guard as terminal
from .approach_capture import fingerprints
from .joint_stations import read, save
from .orchard_physical_pick import observe_dense


def capture(a):
    drive, write = collect.collect_route, collect.save
    names = ("capture_continuous_chunk.py", "continuous_chunk.py")
    research = Path(__file__).resolve().parents[1]
    sources = fingerprints([Path(__file__), Path(observe_dense.__code__.co_filename), *(research/n for n in names)])

    def observed(*args, **kwargs):
        with observe_dense(a.output):
            return drive(*args, **kwargs)

    def signed(path, value):
        if path == a.output/"capture_protocol.json":
            value = value | dict(inputs=value["inputs"] | sources, continuous_sample_mode="passive measured TCP and two RGB views")
        elif path == a.output/"verified_collection.json":
            recorded = {}
            for item in value["captures"]:
                site = item["site"]
                path1, path2 = (a.output/"continuous"/site/n for n in ("recording.json", "samples.jsonl"))
                if path1.is_file() and path2.is_file() and read(path1)["terminal_hold_observed"]:
                    recorded |= fingerprints([path1, path2])
            value = value | dict(inputs=value["inputs"] | recorded, dense_raw=recorded)
        return write(path, value)

    with patch.object(collect, "collect_route", observed), patch.object(collect, "save", signed):
        provider = empty if read(a.plan).get("empty_tray_policy") == empty.POLICY else terminal
        provider.run(a.plan, a.wood, a.output, a.fixed_plugin, a.brake_plugin)


def run(a):
    isolated = guarded.isolated_command

    def capture_local(module, domain, options):
        if module != "full_orchard_terminal_guard" or domain != 94:
            raise ValueError("Use only software-only capture in its original guarded execution domain")
        return isolated("full_orchard_dense_frontier", domain, options)

    def report(snapshot, _split, _fit, output):
        campaign = read(a.output/"campaign_receipt.json")
        accepted, rejected = {}, {}
        for outcome in campaign["attempts"]:
            if outcome["status"] != "complete_route":
                continue
            proof = Path(outcome["verified_snapshot"])
            run, = read(proof)["passes"]
            for site in run["picks"]:
                episode = Path(run["run"])/"continuous"/site
                try:
                    _, files = audit_recording(episode, proof)
                    windows, stats = read_windows(episode, 16)
                    if not windows:
                        raise ValueError("No wholly observed 16-step motion segment")
                except (OSError, ValueError, KeyError) as error:
                    rejected[site] = str(error)
                    continue
                image_files = {i for window in windows for i in window.tracks}
                accepted[site] = dict(episode=str(episode), stats=stats, proof=str(proof),
                    inputs=fingerprints([*files,*image_files]))
        save(a.output/"continuous_admission.json",dict(latest_verified_route=str(snapshot),accepted=accepted,
             rejected=rejected,scope="No phase fit; no unverified or partial raw clips enter continuous training."))
        print(json.dumps({"continuous_roster": {s:p["stats"]["usable"] for s,p in accepted.items()},
                          "rejected": rejected}),flush=True)

    a.previous_split = a.previous_fit = None
    with patch.object(guarded, "isolated_command", capture_local), patch.object(guarded, "fit_verified", report):
        guarded.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    path = lambda v:Path(v).resolve()
    source.add_argument("--plan",type=path)
    source.add_argument("--frontier",type=path)
    for name in ("wood","output","fixed-plugin","brake-plugin"):
        p.add_argument("--"+name,type=path,required=True)
    for name in ("snapshot","campaign","coverage"):
        p.add_argument("--"+name,type=path)
    a=p.parse_args()
    if a.plan:
        capture(a)
    else:
        if not (a.snapshot and a.campaign and a.coverage):
            p.error("A frontier requires the verified snapshot, campaign and coverage")
        run(a)
