"""Run the orchard task harness with the application's isolated Gazebo stack."""

import argparse
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / ".local/apple_vision_rl"
CAMPAIGN = DATA / "20261122_original_orchard_23pt_campaign"
REFERENCES = {
    "340": "serial_original_unload_replays_175",
    "709": "serial_new_three_66_641_709_248",
}


def reference_for(site):
    return (CAMPAIGN / REFERENCES[site] / "captures/pass_001/capture/episodes"
            / f"background_{site}/accepted.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--site", choices=REFERENCES, help="Use a registered local orchard trial (default: 340)")
    target.add_argument("--reference", type=Path, help="Use another witnessed trial's accepted.json")
    parser.add_argument("--bench", type=Path,
                        default=CAMPAIGN / "contact_loaded_stem_254_compliance/four_case_bench/bench_result.json")
    parser.add_argument("--fixed-plugin", type=Path,
                        default=DATA / "build/collection_fixed_parking/libapple_research_fixed_parking.so")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this trial")
    parser.add_argument("--controller", choices=("deepseek", "rules"), default="deepseek")
    parser.add_argument("--task", default="采摘可达的红苹果，确认入筐后安全驶离。")
    parser.add_argument("--first-depth-dropout", action="store_true", help="Invalidate the first wrist depth frame")
    parser.add_argument("--route-evidence", action="append", type=Path, default=[],
                        help="Include earlier same-site departure refusals from a trial archive")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    reference = (args.reference or reference_for(args.site or "340")).resolve()
    bench, fixed_plugin, output = (path.resolve() for path in (args.bench, args.fixed_plugin, args.output))
    evidence = [path.resolve() for path in args.route_evidence]
    if not args.task.strip():
        parser.error("--task cannot be empty")
    if output.exists():
        parser.error(f"Use a new trial directory: {output}")
    for path in (reference, bench, fixed_plugin):
        if not path.is_file():
            parser.error(f"Required local orchard asset is missing: {path}")
    for path in evidence:
        if not path.is_dir():
            parser.error(f"Route evidence directory is missing: {path}")
    env = dict(os.environ, AGRIBOT_VISION_PYTHON=str(Path(__file__).with_name("camera_entry.sh")))
    if args.controller == "deepseek" and not env.get("DEEPSEEK_API_KEY", "").strip():
        if not sys.stdin.isatty():
            parser.error("Set DEEPSEEK_API_KEY in the local environment")
        env["DEEPSEEK_API_KEY"] = getpass.getpass("DeepSeek API key: ").strip()
        if not env["DEEPSEEK_API_KEY"]:
            parser.error("DeepSeek requires an API key")
    command = [
        "bash", str(ROOT / "experiments/orbot_baseline/run.sh"),
        "--reference", str(reference), "--bench", str(bench), "--fixed-plugin", str(fixed_plugin),
        "--output", str(output), "--pick", "--mobile", "--mobile-exit-distance", "1.0",
        "--panorama", "--deepseek-mission", "--deepseek-task", args.task, "--fruit-fill",
        "--stem-drop-m", ".010", "--jaw-extension-mm", "5", "--diagnose-ik",
    ]
    if args.controller == "rules":
        env.pop("DEEPSEEK_API_KEY", None)
        command.append("--mission-rule-baseline")
    if args.first_depth_dropout:
        command.append("--simulate-first-wrist-depth-dropout")
    if args.gui:
        command.extend(("--gui", "--gui-hold-sec", "30"))
    for path in evidence:
        command.extend(("--mission-route-evidence", str(path)))
    code = subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    if code < 0:
        code = 128 - code
    if not output.is_dir():
        return code or 1
    plan = dict(
        scope="gazebo_software_in_the_loop", physical_can=False, controller=args.controller,
        reference=str(reference), task=args.task, first_depth_dropout=args.first_depth_dropout,
        route_evidence=list(map(str, evidence)), process_returncode=code,
    )
    (output / "trial_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    if code:
        return code
    result_file = output / "result.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text())
        if (result.get("physical_can") is False
                and result.get("agent", {}).get("status") == "verified"
                and result.get("mobile", {}).get("complete") is True
                and result["mobile"].get("tray_after_exit", {}).get("inside_tray") is True):
            print(f"Verified harvest: {result_file}")
            return 0
    print(f"Harvest did not meet the end-to-end acceptance criteria: {output}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
