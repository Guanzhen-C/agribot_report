"""Plan retries with a different native-checked angle at a witnessed stop."""

import argparse
import math
from pathlib import Path

from . import full_orchard_aligned_plan as aligned
from . import full_orchard_teacher_hints as teacher
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import UNLOAD_MODE, load_plan
from .full_orchard_hybrid_queue import SPACING_M
from .full_orchard_rolling_campaign import audit_terminal, same_park
from .full_orchard_route import ordered_legs
from .joint_stations import read, save


def angle_key(angle):
    return tuple(round(float(value), 4) for value in angle)


def verified_angles(case, row):
    if ((case["site"], case["run"], case["request"], case["raw"]["base_in_world"]) !=
            (row["site"], row["run"], row["registered_request"], row["measured_base"])):
        raise ValueError("A new direction must be checked at its exact measured stop")
    proposed = set(map(angle_key, case["proposed"]))
    skipped = set(map(angle_key, case["excluded_angles"]))
    checked = {angle_key(r["angle"]) for r in row["tested"] if r["labels"] == [1] * 4}
    angles = list(map(angle_key, row["passing"]))
    if any(a not in proposed or a not in checked or a in skipped or len(a) != 2 or
           not all(map(math.isfinite, a)) or abs(a[0]) > 1.2 or not -.65 <= a[1] <= .7 for a in angles):
        raise ValueError("Every priority must be new and independently pass the complete native chain")
    return angles


def exhausted(angle, capture, site):
    authority = read(capture / "capture_protocol.json")
    model = authority.get("model_for", {}).get(site)
    if model is None:
        raise ValueError("Missing physical target identity for a previous attempt")
    path = capture / "harvest.json"
    events = read(path)["events"]
    used = any(e["event"] == "candidate_search_progress" and e["model"] == model and
               angle_key((e["azimuth_rad"], e["elevation_rad"])) == angle for e in events)
    return used, fingerprints([path])


def spaced(rows):
    selected, deferred = [], []
    for row in sorted(rows, key=lambda r: r[0]["arc_m"]):
        if selected and row[0]["arc_m"] - selected[-1][0]["arc_m"] < SPACING_M:
            deferred.append(row[1])
        else:
            selected.append(row)
    return selected, deferred


def run(campaign, sweep, runs, output):
    protocol, outcomes, terminal = (sweep / name for name in ("protocol.json", "outcomes.json", "terminal.json"))
    source, results, proof = map(read, (protocol, outcomes, terminal))
    seal = fingerprints([protocol, outcomes])
    if (any(proof["inputs"].get(k) != v for k, v in seal.items()) or
            proof["tried"] != len(source["cases"]) or proof["tried"] != len(results["rows"])):
        raise ValueError("Wait for the complete signed, measured-pose preflight")
    require_hashes(proof["inputs"])
    inv_file = campaign / "route_fruit_inventory.json"
    inv = read(inv_file)
    anchors = inv["anchors"]
    visits, inputs = {}, proof["inputs"] | inv["inputs"] | fingerprints([terminal, inv_file, Path(__file__)])
    for path in dict.fromkeys(runs):
        entries, signed = audit_terminal(path)
        require_hashes(signed)
        inputs |= signed
        for entry in entries:
            visits.setdefault(entry["site"], []).append(entry)
    cases = {(r["site"], r["run"]): r for r in source["cases"]}
    decided, selected = [], []
    identity = set()
    baseline = None
    for row in results["rows"]:
        site, run_path = row["site"], row["run"]
        case = cases[(site, run_path)]
        angles = verified_angles(case, row)
        if not angles:
            continue
        prior = visits.get(site, [])
        request = case["request"]
        if any(v["status"] == "captured_full_route" for v in prior):
            status = "already_collected"
        elif any(v["status"] == "approach_aborted" and same_park(request, v["park"]["pose"]) for v in prior):
            status = "known_bad_parking"
        else:
            status = "pending"
        accepted = []
        for angle in angles if status == "pending" else ():
            for record in prior:
                if (record["run"] == run_path or record["status"] != "pick_refused" or
                        not same_park(request, record["park"]["pose"]) or
                        "no collision-checked approach" not in (record.get("reason") or "")):
                    continue
                seen, signed = exhausted(angle, Path(record["run"]), site)
                inputs |= signed
                if seen:
                    break
            else:
                accepted.append(angle)
        decided.append(dict(site=site, request=request, planning_run=run_path,
                            decision=status if status != "pending" or accepted else "angle_already_tried"))
        if not accepted or site in identity:
            continue
        archived = Path(read(Path(case["registration"]))["plan"])
        spec, _ = load_plan(archived, allow_unloading=True)
        if [p["pose"] for p in anchors] != spec["fixed_waypoints"] or spec["unload_mode"] != UNLOAD_MODE:
            raise ValueError("Keep original waypoints and original simulated cargo rules")
        baseline = spec if baseline is None else baseline
        if any(spec[k] != baseline[k] for k in ("source", "start", "full_map")):
            raise ValueError("Do not combine different routes or orchard assets")
        park, = [l["harvest"] for l in spec["legs"] if l["harvest"] and site in l["harvest"]["sites"]]
        if park["pose"] != request or "rejoin" in park:
            raise ValueError("Reuse only the exact measured stop with readily reproducible ingress")
        stop = {k: v for k, v in park.items() if k != "lead_in"} | {"sites": [site]}
        length = math.dist(park["lead_in"][:2], request[:2]) if "lead_in" in park else 1.6
        selected.append((stop, site, length, [dict(angle=a, checked_base=row["measured_base"]) for a in accepted]))
        identity.add(site)
        inputs |= spec["inputs"] | fingerprints([archived])
    selected, deferred = spaced(selected)
    require_hashes(inputs)
    output.mkdir(parents=True, exist_ok=False)
    selection = output / "retry_selection.json"
    save(selection, dict(inputs=inputs, candidates=decided, retained=[r[1] for r in selected], deferred=deferred,
                         scope="Previously untried directions; stops, route and live guards remain unchanged."))
    if not selected:
        return True
    raw = output / "unqualified_plan.json"
    original = {k: v for k, v in baseline.items() if k != "teacher_hints"}
    save(raw, original | dict(legs=ordered_legs(anchors, [r[0] for r in selected]),
                              inputs=inputs | fingerprints([selection])))
    fresh = output / "aligned"
    if not aligned.run(campaign, raw, fresh, {site: length for _, site, length, _ in selected}):
        return False
    plan_file = fresh / "capture_pass.json"
    plan, _ = load_plan(plan_file, allow_unloading=True)
    hints = {site: dict(request=stop["pose"], options=options) for stop, site, _, options in selected}
    hint_file = output / "teacher_hints.json"
    save(hint_file, dict(schema=teacher.SCHEMA, inputs=plan["inputs"] | fingerprints([plan_file]), hints=hints,
                         scope="Only candidate order changes. A fresh live plan and all physical guards still apply."))
    save(output / "capture_pass.json", plan | dict(teacher_hints=str(hint_file),
                                                   inputs=plan["inputs"] | fingerprints([hint_file])))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    to_path = lambda value: Path(value).resolve()
    for key in ("campaign", "sweep", "output"):
        parser.add_argument("--" + key, type=to_path, required=True)
    parser.add_argument("--run", type=to_path, action="append", required=True)
    args = parser.parse_args()
    if not run(args.campaign, args.sweep, args.run, args.output):
        raise SystemExit(1)
