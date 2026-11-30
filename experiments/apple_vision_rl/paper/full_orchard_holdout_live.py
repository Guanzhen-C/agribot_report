"""Re-run a frozen full-route test cohort as annotated, parked Gazebo trials."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from scipy.spatial.transform import Rotation

from . import collect
from .approach_capture import fingerprints, require_hashes
from .full_orchard_fitting import SCHEMA as FIT_SCHEMA
from .joint_stations import read, save


SCHEMA = "original-orchard-parked-closed-loop-holdout-v1"
POLICIES = ("teacher", "matched_flow", "adjacent_physical_phases")


def freeze(split, fit, output):
    spec = read(split)
    comparison = fit / "phase_comparison.json"
    trained = fit / "training_protocol.json"
    scores = read(comparison)
    require_hashes(spec["inputs"] | scores["inputs"] | read(trained)["inputs"])
    if spec["schema"] != FIT_SCHEMA or Path(read(trained)["original_split"]).resolve() != split:
        raise ValueError("The closed-loop cohort must use the model's frozen test split")
    test = spec["groups"]["test"]
    test_trees = {row["tree"] for row in test}
    exposed = {row["tree"] for group in ("training", "validation") for row in spec["groups"][group]}
    if len(test_trees) < 2 or test_trees & exposed:
        raise ValueError("Keep a nonempty, tree-disjoint test cohort")
    checkpoints = {name: Path(scores["checkpoints"][name]).resolve() for name in POLICIES[1:]}
    inputs = [split, trained, comparison, Path(__file__), Path(collect.__file__),
              collect.EXPERIMENT / "full_local.py", collect.EXPERIMENT / "run_full_local.sh",
              collect.EXPERIMENT / "task_vla_rollout.py", *checkpoints.values()]
    stations, seen = [], set()
    for row in test:
        run = Path(row["run"])
        episode = run / "episodes" / row["site"]
        receipt = episode / "accepted.json"
        captured = read(receipt)
        protocol = run / "capture_protocol.json"
        archive = read(protocol)
        require_hashes(captured["inputs"] | archive["inputs"])
        plan = Path(archive["plan"])
        original = Path(read(plan)["source"])
        wood, = (Path(p) for p in archive["inputs"] if Path(p).name == "orchard_wood_mesh.json")
        sample = Path(row["path"])
        if (row["source"] != "full_route" or row["site"] != captured["site"] or sample in seen or
                Path(captured["data"]) != sample or captured["status"] != "accepted"):
            raise ValueError("The held-out station does not match a distinct captured episode")
        seen.add(sample)
        finished = run / "verified_collection.json"
        terminal = read(finished)
        require_hashes(terminal["inputs"])
        if terminal["full_route"] is not True:
            raise ValueError("Use only held-out stations witnessed on the entire 23-point route")
        x, y, _, *quat = captured["actual_base_in_world"]
        yaw = float(Rotation.from_quat(quat).as_euler("xyz")[2])
        stations.append(dict(site=row["site"], tree=row["tree"], park=[x, y, yaw], source=str(original),
                             wood_cache=str(wood), reference=str(receipt)))
        inputs.extend([protocol, receipt, finished, sample, plan, wood, original / "world.sdf",
                       original / "vehicle.sdf", original / "vehicle.urdf", original / "rdk/mission.json"])
    output.mkdir(parents=True, exist_ok=False)
    save(output / "protocol.json", dict(schema=SCHEMA, split=str(split), stations=stations,
                                        checkpoints={key: str(value) for key, value in checkpoints.items()},
                                        policies=POLICIES, inputs=fingerprints(inputs),
                                        scope="Parked original-fruit simulation; simulator target annotation; "
                                              "no navigation or training on these trials."))


def run(protocol):
    spec = read(protocol)
    require_hashes(spec["inputs"])
    if spec["schema"] != SCHEMA or tuple(spec["policies"]) != POLICIES:
        raise ValueError("Expected the frozen policy and station manifest")
    output = protocol.parent
    progress = output / "results.json"
    if progress.exists():
        raise FileExistsError(progress)
    trials = []
    with collect.simulation_slot(), ExitStack() as stack:
        stack.enter_context((output / "run.lock").open("x"))
        for i, station in enumerate(spec["stations"]):
            order = POLICIES if i % 2 == 0 else (POLICIES[0], *reversed(POLICIES[1:]))
            catalogue = {key: station[key] for key in ("source", "wood_cache")}
            request = {"context": None, "park": station["park"]}
            for name in order:
                adapter = None if name == "teacher" else Path(spec["checkpoints"][name])
                trial = collect.execute_trial(output / name, catalogue, station, request, i, 0,
                                              adapter=adapter)
                episode = Path(trial["episode"])
                harvest = episode / "harvest.json"
                events = read(harvest)["events"] if harvest.is_file() else []
                phases = [e["action"] for e in events if e["event"] == "task_action_executed"]
                trial.update(policy=name, site=station["site"], tree=station["tree"], executed=phases,
                             inputs=fingerprints(p for p in (Path(trial["log"]), episode / "mission.json", harvest)
                                                 if p.is_file()))
                trials.append(trial)
                summary = {p: {"accepted": sum(row["status"] == "accepted" for row in trials if row["policy"] == p),
                               "attempted": sum(row["policy"] == p for row in trials)} for p in POLICIES}
                collect.save(progress, dict(schema=SCHEMA, protocol=str(protocol), scope=spec["scope"],
                                            results=trials, summary=summary,
                                            planned=len(spec["stations"]) * len(POLICIES)))
                print(json.dumps({k: trial.get(k) for k in ("policy", "site", "status", "reason", "executed")}), flush=True)
        require_hashes(spec["inputs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("freeze")
    for field in ("split", "fit", "output"):
        prepare.add_argument("--" + field, type=lambda path: Path(path).resolve(), required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--protocol", type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.split, args.fit, args.output)
    else:
        run(args.protocol)


if __name__ == "__main__":
    main()
