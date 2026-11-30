"""Compare frozen grasp adapters on the same held-out visual, drive-to-cargo route."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from .catalog import file_hash
from .grip_capture import SCHEMA
from .joint_stations import read, save
from .mobile_batch import LAUNCHER, REPO, result


MODES = ("legacy_resample", "fresh_parking")


def run(args):
    capture_path, fit_path = args.capture / "protocol.json", args.fit / "plan.json"
    cap, fit = read(capture_path), read(fit_path)
    names = {r["site"] for r in cap["rows"] if r["split"] == "test" and r["route_clear"] and r["index"] == 0}
    if (cap["schema"] != SCHEMA or args.site not in names or
            file_hash(capture_path) != fit["inputs"][str(capture_path.resolve())]):
        raise ValueError("Use a held-out site on the frozen drive-capable test roster")
    route = read(args.route_roster)
    chosen, = [r for r in route["selected"] if r["site"] == args.site]
    target, = [r for r in cap["rows"] if r["id"] == args.site+"_nominal"]
    if chosen["park"] != target["park"] or chosen["tree"] != target["tree"]:
        raise ValueError("The experimental and route engineering records disagree")
    fit_summary = args.fit / "summary.json"
    summary = read(fit_summary)
    if summary["plan_sha256"] != file_hash(fit_path):
        raise ValueError("Unverified model fit plan")
    models = {mode: (args.fit / mode / "candidate_task.safetensors").resolve() for mode in MODES}
    inputs = {str(path.resolve()): file_hash(path) for path in (capture_path, fit_path, fit_summary, args.route_roster,
              args.detector / "fit.json", LAUNCHER, *models.values())}
    if any(inputs[str(path)] != summary["models"][mode]["sha256"] for mode, path in models.items()):
        raise ValueError("Adapter differs from the frozen data comparison")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    base = ["bash", str(LAUNCHER), "--catalog", cap["catalogue"], "--full-map", route["full_map"], "--chain", cap["chain"],
            "--visual-fit", str(args.detector.resolve()), "--site", args.site, "--overview-first", "--ik-priority",
            "--tight-tracking", "--record-contacts", "--record-video", "--wood-overlay", "--verify-map-path",
            "--observed-egress", "--predictive-egress-stop", "--pregrasp-retry", "--budget", str(cap["budget"])]
    for name in ("start", "park", "exit"):
        base += ["--"+name, *map(str, chosen[name])]
    plan = {mode: base+["--adapter", str(path), "--output", str(root / mode)] for mode, path in models.items()}
    save(root / "protocol.json", dict(site=args.site, tree=chosen["tree"], inputs=inputs, commands=plan,
         scope="Matched known route on a training-disjoint tree. Actual RGB-D qualification, ingress, manipulation, and egress."))
    trials = {}
    for mode, cmd in plan.items():
        with (root / f"{mode}.log").open("x") as log:
            child = subprocess.run(cmd, cwd=REPO, env=dict(os.environ, APPLE_RL_RMW="rmw_cyclonedds_cpp",
                OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"), stdout=log, stderr=subprocess.STDOUT, check=False)
        evidence = result(root / mode, child.returncode)
        ledger = Path(evidence["arm_log"])
        events = read(ledger)["events"] if ledger.is_file() else []
        expected_binding = any(e.get("site") == args.site for e in events if e["event"] == "paper_visual_target_bound")
        evidence.update(correct_visual_binding=expected_binding, complete_requested_task=expected_binding and evidence["clean_completed"])
        save(root / f"{mode}_outcome.json", evidence)
        trials[mode] = evidence
        print(json.dumps(dict(mode=mode, mission_status=evidence["mission_status"], error=evidence["error"],
                              correct_visual_binding=expected_binding, complete=evidence["complete_requested_task"])), flush=True)
    save(root / "summary.json", dict(site=args.site, tree=chosen["tree"], results=trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "fit", "route-roster", "detector", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--site", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
