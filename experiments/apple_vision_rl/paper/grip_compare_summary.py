"""Aggregate the frozen held-out rosters without dropping blocked or failed runs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .arrival_error import residual
from .catalog import file_hash
from .grip_mobile_compare import MODES
from .joint_stations import read, save


def measurement(mode_path, job):
    file = mode_path / "records" / f"{job['id']}.json"
    data = read(file)
    if data["job"] != job:
        raise ValueError("Collected arm episode has changed its frozen assignment")
    archive = Path(data["episode"]) / "harvest.json"
    events = read(archive)["events"] if archive.is_file() else []
    pose = next((e["base_in_world"] for e in events if e["event"] == "paper_parking_observed"), None)
    model_steps = [dict(phase=e["guard_state"], action=e["action"], accepted=e["accepted"], margin=e["margin"])
                   for e in events if e["event"] == "task_policy_step"]
    return dict(status=data["status"], reason=data.get("reason"), actual_pose=pose, last_step=model_steps[-1] if model_steps else None,
                contact=any(e["event"] == "stem_contacts_confirmed" for e in events),
                deposited=any(e["event"] == "fruit_deposited" for e in events), proof=str(file), sha256=file_hash(file))


def run(args):
    fit_plan, fit_summary = args.fit / "plan.json", read(args.fit / "summary.json")
    if file_hash(fit_plan) != fit_summary["plan_sha256"]:
        raise ValueError("The frozen training plan changed")
    models = {name: "policy_"+fit_summary["models"][name]["sha256"][:12] for name in MODES}
    protocols = {"primary": args.capture, "map_offsets": args.capture / "map_offsets"}
    rows, groups = [], {}
    for scope, path in protocols.items():
        protocol = path / "protocol.json"
        test = [r for r in read(protocol)["rows"] if r["split"] == "test"]
        for job in test:
            results = {n: measurement(path / m, job) for n, m in models.items()}
            a, b = [r["actual_pose"] for r in results.values()]
            difference = None if a is None or b is None else residual(a, b)
            rows.append(dict(scope=scope, tree=job["tree"], id=job["id"], footprint_clear=job["footprint_clear"],
                             between_runs_xy_m=None if difference is None else math.hypot(*difference[:2]),
                             between_runs_yaw_rad=None if difference is None else abs(difference[-1]), results=results))
        limited = [r for r in rows if r["scope"] == scope]
        groups[scope] = dict(planned=len(test), protocol_sha256=file_hash(protocol), by_model={name: dict(
            outcomes=dict(Counter(r["results"][name]["status"] for r in limited)),
            contact=sum(r["results"][name]["contact"] for r in limited), deposited=sum(r["results"][name]["deposited"] for r in limited))
                               for name in models})
    save(args.output, dict(records=rows, groups=groups, models=models, scope="Two parked, annotated substudies; the same test trees recur across poses."))
    print(json.dumps(groups), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "capture", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
