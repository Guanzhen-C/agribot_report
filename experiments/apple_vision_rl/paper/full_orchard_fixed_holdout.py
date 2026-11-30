"""Evaluate newly collected orchard demonstrations against an unchanged held-out split."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_dataset import SCHEMA as LEDGER
from .full_orchard_fitting import SCHEMA, recorded_site
from .joint_stations import read, save


ROLES = ("training", "validation", "test")


def extend(groups, samples):
    cohorts = [{r["tree"] for r in groups[role]} for role in ROLES]
    if not all(cohorts) or cohorts[0]&cohorts[1] or cohorts[0]&cohorts[2] or cohorts[1]&cohorts[2]:
        raise ValueError("The original split must be nonempty and disjoint by tree")
    frozen = [r for name in ROLES for r in groups[name]]
    seen = {r["path"] for r in frozen}
    if len(seen) != len(frozen) or len({r["path"] for r in samples}) != len(samples):
        raise ValueError("A recording cannot appear twice")
    by_path = {r["path"]: r for r in samples}
    for row in frozen:
        if row["source"] == "full_route" and by_path.get(row["path"]) != row:
            raise ValueError("Every previous complete route sample must be preserved unchanged")
    reserved = cohorts[1] | cohorts[2]
    added, reserved_additions = [], []
    for record in samples:
        if record["path"] not in seen:
            target = reserved_additions if record["tree"] in reserved else added
            target.append(record)
    return groups | {"training": [*groups["training"], *added]}, added, reserved_additions


def freeze(previous, ledger, out):
    base, observed = read(previous), read(ledger)
    if base["schema"] != SCHEMA or observed["schema"] != LEDGER:
        raise ValueError("Use an already frozen split and the newest audited full-route ledger")
    inputs = base["inputs"] | observed["inputs"] | fingerprints([previous, ledger, Path(__file__)])
    require_hashes(inputs)
    items = []
    for name, entry in sorted(observed["sites"].items()):
        for sample in entry["full_route"]:
            path = Path(sample["path"]).resolve()
            if sample["route_complete"] is not True or sample["site"] != name or recorded_site(path) != name:
                raise ValueError("Only matching, verified complete-route demonstrations can be added")
            items.append(dict(path=str(path), site=name, tree=entry["tree"], source="full_route", run=sample["run"]))
    groups, added, held = extend(base["groups"], items)
    if not added:
        raise ValueError("No new complete-route demonstration outside the frozen validation and test trees")
    save(out, base | dict(ledger=str(ledger), groups=groups, previous_split=str(previous), added=added,
                          withheld_new_recordings=held, inputs=inputs | fingerprints([Path(r["path"]) for r in added]),
                          scope="Only training examples enlarged; both evaluation cohorts unchanged. Research only."))
    print(json.dumps(dict(added=len(added), withheld=len(held), counts={k:len(v) for k,v in groups.items()})), flush=True)


def compare(previous, current, out):
    directories = (previous, current)
    summaries = [p/"phase_comparison.json" for p in directories]
    train = [p/"training_protocol.json" for p in directories]
    runs, settings = list(map(read, summaries)), list(map(read, train))
    definitions = [Path(r["original_split"]) for r in settings]
    prior, new = map(read, definitions)
    keys = ("steps", "seed", "learning_rate", "weights")
    if (new["previous_split"] != str(definitions[0]) or new["init"] != prior["init"] or
            new["view_schema"] != prior["view_schema"] or any(settings[0][k] != settings[1][k] for k in keys) or
            any(prior["groups"][role] != new["groups"][role] for role in ROLES[1:]) or
            new["groups"]["training"] != [*prior["groups"]["training"], *new["added"]]):
        raise ValueError("The two runs did not keep the same evaluation recordings and training setup")
    inputs = fingerprints([*summaries, *train, *definitions, Path(__file__)])
    for row in [*runs, *settings, prior, new]:
        inputs |= row["inputs"]
    require_hashes(inputs)
    table = {}
    for which, run in zip(("before", "after"), runs, strict=True):
        scored = run["results"]
        table[which] = {}
        for candidate, result in scored.items():
            table[which][candidate] = {}
            for role in ROLES[1:]:
                if [r["episode"] for r in result[role]["episodes"]] != [r["path"] for r in prior["groups"][role]]:
                    raise ValueError("Evaluation outputs do not match the frozen episode list")
                table[which][candidate][role] = {k:result[role][k] for k in ("correct", "total", "complete")}
    save(out, dict(comparison=table, added_sites=[r["site"] for r in new["added"]], inputs=inputs,
                   scope="Same held-out offline observations only; does not certify a closed-loop harvest."))
    print(json.dumps(table), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    path = lambda value: Path(value).resolve()
    for mode, fields in (("freeze", ("previous", "ledger", "output")),
                         ("compare", ("previous", "current", "output"))):
        p = commands.add_parser(mode)
        for key in fields:
            p.add_argument("--"+key, type=path, required=True)
    a = cli.parse_args()
    if a.command == "freeze":
        freeze(a.previous, a.ledger, a.output)
    else:
        compare(a.previous, a.current, a.output)
