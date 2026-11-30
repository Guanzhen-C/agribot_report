"""Matched local Gazebo repeat study of the single witness-directed recheck."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from .catalog import file_hash
from .joint_stations import read, save
from .mobile_batch import LAUNCHER, REPO
from .pair_live import analyze


SCHEMA = "settled-witness-budget-v1"
MODES = ("baseline", "witness_retry")


def freeze(args):
    case = args.case.resolve()
    src = case / "mission.json"
    target_info = case / "harvest.json"
    mission, harvest = read(src), read(target_info)
    manifest = mission["manifest"]
    mobile, chain, vla = manifest["mobile_research"], manifest["paper_chain"], harvest["vla"]
    if not (mobile["repark"] and mobile["observe_start"] and mobile["short_straight"] and
            mobile["observed_egress"] and mobile["verify_map_path"] and not mobile.get("transit_relative_selection") and
            mobile["exit"] is not None and "wood_projection" in mobile["map"]):
        raise ValueError("Use an intact observed-start repark with no transit feature intervention")
    picked, = [r["site"] for r in harvest["events"] if r["event"] == "vla_target_selected"]
    sites = [manifest[k] for k in ("paper_target_site", "paper_context_site")]
    grid, detector = Path(mobile["map"]["source"]), Path(chain["visual_target"]["fit"])
    adapter = Path(vla["adapter"])
    if (file_hash(adapter) != vla["adapter_sha256"] or file_hash(detector / "fit.json") != chain["visual_target"]["fit_sha256"] or
            file_hash(grid) != mobile["map"]["source_yaml_sha256"]):
        raise ValueError("Archived policy, visual detector or map changed")
    from .mobile_map import Grid

    image = Grid.read(grid).image_path
    if file_hash(image) != mobile["map"]["source_image_sha256"]:
        raise ValueError("Native map image changed")
    paths = [src, target_info, args.catalogue, adapter, detector / "fit.json", Path(chain["weights"]), grid, image, LAUNCHER,
             Path(__file__), *(Path(__file__).with_name(f"{name}.py") for name in
                              ("chain_runtime", "stage_budget", "mobile_trial", "repark_planning"))]
    argv = ["bash", str(LAUNCHER), "--catalog", str(args.catalogue.resolve()), "--full-map", str(grid),
            "--chain", chain["weights"], "--adapter", str(adapter), "--visual-fit", str(detector),
            "--visual-variant", chain["visual_target"]["variant"], "--site", sites[0], "--context-site", sites[1],
            "--instruction-side", mobile["instruction_side"], "--park", *map(str, mobile["park"]),
            "--exit", *map(str, mobile["exit"]), "--budget", str(chain["budget"]), "--overview-first",
            "--record-video", "--record-contacts", "--wood-overlay", "--verify-map-path", "--observed-egress",
            "--repark", "--observe-start", "--short-straight"]
    for enabled, flag in ((chain.get("ik_priority"), "ik-priority"), (mobile.get("adaptive_stow"), "adaptive-stow"),
                          ("FollowPath.vx_std" in mobile["parking_profile"], "tight-tracking"),
                          (manifest.get("paper_pregrasp_retry"), "pregrasp-retry"),
                          (mobile.get("predictive_egress_stop"), "predictive-egress-stop")):
        if enabled:
            argv.append("--"+flag)
    if mobile.get("active_observe"):
        if mobile["active_observe"] == "learned":
            raise ValueError("Use the unchanged fixed observation policy for this comparison")
        argv += ["--active-observe", mobile["active_observe"]]
    order = tuple(np.random.default_rng(args.seed).permutation(MODES))
    jobs = [dict(id=f"block{block+1:02d}_{mode}", mode=str(mode), block=block+1)
            for block in range(args.blocks) for mode in (order if block % 2 == 0 else order[::-1])]
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(schema=SCHEMA, source=str(case), expected_site=picked, args=argv, jobs=jobs,
          seed=args.seed, per_park_budget=chain["budget"], inputs={str(p.resolve()): file_hash(p) for p in paths},
          scope="One known tree, repeated observed starts and independent Gazebo processes. No claim of unseen-tree performance."))
    print(json.dumps(dict(planned=len(jobs), order=[j["id"] for j in jobs])), flush=True)


def run(args):
    root = args.output.resolve()
    protocol = root / "protocol.json"
    plan = read(protocol)
    if plan["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Witness comparison inputs have changed")
    evidence = []
    for job in plan["jobs"]:
        name = job["id"]
        output, outcome = root / name, root / f"{name}_outcome.json"
        if outcome.is_file():
            evidence.append(read(outcome))
            continue
        argv = plan["args"]+["--output", str(output)]
        if job["mode"] == "witness_retry":
            argv.append("--evidence-guided-retry")
        with (root / f"{name}.log").open("x") as log:
            result = subprocess.run(argv, cwd=REPO, env=dict(os.environ, APPLE_RL_RMW="rmw_cyclonedds_cpp",
                OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"), stdout=log, stderr=subprocess.STDOUT, check=False)
        h = output / "harvest.json"
        events = read(h)["events"] if h.is_file() else []
        checked = [r for r in events if r["event"] == "chain_candidate_verified"]
        row = analyze(output, dict(attempt_id=name, expected=plan["expected_site"], parked=False), result.returncode) | dict(
            **job, invoked=argv, rechecked=any(r["repeat"] for r in checked), arrived_reacquired=any(
                e["event"] == "repark_target_reacquired" for e in events), full_checks=len(checked),
            verified_plan=any(r["labels"] == [1]*4 for r in checked))
        save(outcome, row)
        evidence.append(row)
        print(json.dumps({key: row[key] for key in ("id", "arrived_reacquired", "rechecked", "full_checks", "verified_plan",
                                                   "single_target_grasp", "paired_task_passed", "error")}), flush=True)
    stages = ("arrived_reacquired", "rechecked", "verified_plan", "single_target_grasp", "paired_task_passed")
    results = {mode: dict(attempts=sum(r["mode"] == mode for r in evidence), **
                          {key: sum(r[key] for r in evidence if r["mode"] == mode) for key in stages},
                          status=dict(Counter(r["mission_status"] for r in evidence if r["mode"] == mode))) for mode in MODES}
    save(root / "summary.json", dict(protocol_sha256=file_hash(protocol), results=results, evidence=evidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("freeze", freeze), ("run", run)):
        command = commands.add_parser(name)
        command.add_argument("--output", required=True, type=Path)
        command.set_defaults(fn=fn)
        if name == "freeze":
            command.add_argument("--case", required=True, type=Path)
            command.add_argument("--catalogue", required=True, type=Path)
            command.add_argument("--blocks", default=2, type=int, choices=range(1, 7))
            command.add_argument("--seed", default=212, type=int)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
