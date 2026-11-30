"""Reconcile wheel motor, odometry, and ground contact records without running a controller."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import measured_leg, unique
from .joint_stations import read, save
from .orchard_four_wheel_brake import SCHEMA, TRACE
from .orchard_mobile_scout_evidence import command_receipts
from .stem_axis_mobile_result import chassis
from .terminal_stop import ANGULAR_STOP_RADPS, LINEAR_STOP_MPS, MAX_BRAKE_ENTRY_MPS


PHASE = "mobile_to_pickup"
WITNESS_S = .80
COMMAND_LATENCY_S = .12
WHEELS = ("front_left", "front_right", "rear_left", "rear_right")


def records(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def motor_witness(rows, t0, enabled, torque):
    if not rows or any(r["enabled"] is not enabled or not r["motor_ok"] for r in rows):
        return None
    if any(b["sim_s"] <= a["sim_s"] or b["received"] < a["received"] for a, b in zip(rows, rows[1:])):
        return None
    limits = [torque, torque] if enabled else [0., 0.]
    before = [r for r in rows if t0-.25 <= r["sim_s"] <= t0 and r["vx_cmd"] > 0.]
    after = [r for r in rows if t0 <= r["sim_s"] <= t0+WITNESS_S and r["drive_seen"] and r["zero_cmd"]]
    if (not before or len(after) < 8 or after[0]["sim_s"]-t0 > COMMAND_LATENCY_S or
            after[-1]["sim_s"] < t0+WITNESS_S-.05 or
            any(r["front_brake"] or r["fmax_nm"][:2] != [0., 0.] for r in before) or
            any(r["front_brake"] is not enabled or r["fmax_nm"][:2] != limits or
                (enabled and r["target_radps"][:2] != [0., 0.]) for r in after)):
        return None
    return dict(applied=enabled, first_zero_seen_s=after[0]["sim_s"], motor_delay_s=after[0]["sim_s"]-t0,
                before=before[-1], zero=after[0], sample_count=len(after))


def coast(mission, raw_odom, wheels, contact_rows, enabled, torque):
    events = mission["events"]
    brake = unique(events, "registered_arc_brake", phase=PHASE)
    arrival = unique(events, "mobile_leg_observed", phase=PHASE)
    if not brake or not arrival:
        return None
    t0, end = brake["source_stamp_sec"], arrival["sim_time"]
    start_speed = brake["twist"][0]
    if not LINEAR_STOP_MPS < start_speed <= MAX_BRAKE_ENTRY_MPS or end-t0 < WITNESS_S:
        raise ValueError("Comparison needs the original bounded stop command")
    coast_rows = [r for r in raw_odom if t0 < r["sim_time_sec"] <= end]
    if (not coast_rows or any(r["permitted"] or r["drive_command"] != [0., 0.] for r in coast_rows) or
            abs(coast_rows[-1]["measured_twist"][0]) > LINEAR_STOP_MPS):
        return None
    samples = [dict(t=r["sim_time_sec"]-t0, vx=r["measured_twist"][0],
                    wyaw=r["measured_twist"][1], travel_m=math.dist(brake["xy"], r["pose"][:2]))
               for r in coast_rows]
    names = {wheel: f"/apple_rl/mobile_contact/{wheel}_wheel_link" for wheel in WHEELS}
    count, feet = Counter(), Counter()
    for row in contact_rows:
        if t0 <= row["sim_ns"]*1e-9 <= t0+WITNESS_S:
            count[row["topic"]] += 1
            feet[row["topic"]] += int(any(name.endswith("::ground_collision") for pair in row["pairs"] for name in pair))
    support = {wheel: dict(messages=count[topic], ground=feet[topic]) for wheel, topic in names.items()}
    motors = motor_witness(wheels, t0, enabled, torque)
    if not motors or any(v["messages"] < 12 for v in support.values()):
        return None
    return dict(brake_pose=brake["xy"], brake_time_s=t0, entry_mps=start_speed,
                highest_coast_mps=max(r["vx"] for r in samples),
                coast_m=math.dist(brake["xy"], arrival["actual_pose"][:2]), arrival=arrival, trajectory=samples,
                support=support, motor=motors)


def paired(control, trial):
    a, b = control["stop"], trial["stop"]
    if not a or not b:
        return None
    error = abs(a["entry_mps"]-b["entry_mps"])
    pose_gap = math.dist(a["brake_pose"], b["brake_pose"])
    return dict(profile=control["profile"], entry_speed_gap_mps=error, entry_position_gap_m=pose_gap,
                reduction_m=a["coast_m"]-b["coast_m"], comparable=error <= .025 and pose_gap <= .035)


def audit(root, out):
    protocol = root / "protocol.json"
    cfg = read(protocol)
    study = cfg["wheel_brake_study"]
    if study["schema"] != SCHEMA or study["mode"] != "drive_only":
        raise ValueError("Expected the registered matched drive-only experiment")
    signed = cfg["inputs"] | fingerprints([protocol, Path(__file__)])
    require_hashes(signed)
    rows = []
    for key, profile, enabled in study["trial_order"]:
        folder, receipt = root / key, root / (key+".json")
        run = read(receipt)
        require_hashes(run["inputs"])
        signed |= run["inputs"] | fingerprints([receipt])
        mission, arm = read(folder / "mission.json"), read(folder / "harvest.json")
        identity = dict(run=key, profile=profile, enabled=enabled, mode=study["mode"],
                        protocol_sha256=file_hash(protocol))
        if (mission.get("wheel_brake_study") != identity or mission["physical_can"] or
                mission.get("harvested") or arm["harvested"]):
            raise ValueError("This is not a declared chassis-only stop")
        contacts = folder / "base_contacts.jsonl"
        stop = coast(mission, records(folder / "nav_truth.jsonl"), records(folder / TRACE),
                     records(contacts), enabled, study["torque_nm"])
        comms = command_receipts(folder / "nav_truth.jsonl", mission["events"])
        contact = chassis(contacts, mission["manifest"]["mobile_research"]["contact_topics"])
        fixed = unique(arm["events"], "fixed_parking_pose_witness")
        stationary = unique(mission["events"], "brake_settled_before_fixture")
        fixed_settled = unique(mission["events"], "brake_fixed_settling")
        # The drive-only probe never harvests. Distinguish the legacy post-save
        # print exception from a failure during the observed physical stop.
        runner_log = (folder.with_suffix(".log")).read_text()
        reported = (run["process_exit"] == 1 and "harvested" not in mission and
                    runner_log.rstrip().endswith("KeyError: 'harvested'") and
                    'harvested=mission.report["harvested"]' in runner_log and
                    not unique(arm["events"], "failed"))
        physics_passed = bool((run["process_exit"] == 0 or reported) and
                      mission["status"] == "brake_probe_succeeded" and stop and
                      contact["instrumented"] and not contact["unexpected"] and PHASE in comms and
                      fixed and fixed["translation_m"] <= .002 and fixed["rotation_rad"] <= .015 and
                      all(r and abs(r["vx_mps"]) <= LINEAR_STOP_MPS and abs(r["yaw_radps"]) <= ANGULAR_STOP_RADPS
                          for r in (stationary, fixed_settled)) and
                      measured_leg(mission["events"], PHASE, mission["initial_observed_base"]))
        rows.append(dict(run=key, profile=profile, front_brakes=enabled, status=mission["status"],
                         error=mission.get("error"), stop=stop, fixed=fixed, fixed_settled=fixed_settled,
                         contact=contact, comms=comms, physics_passed=physics_passed,
                         post_save_report_error=reported, process_exit=run["process_exit"]))
    pairs = []
    for profile in cfg["profiles"]:
        a, = [r for r in rows if r["profile"] == profile and not r["front_brakes"]]
        b, = [r for r in rows if r["profile"] == profile and r["front_brakes"]]
        pair = paired(a, b)
        if pair is not None:
            pairs.append(pair)
    admitted = (all(r["physics_passed"] for r in rows if r["front_brakes"]) and
                any(p["comparable"] and p["reduction_m"] > 0 for p in pairs))
    save(out, dict(schema=SCHEMA, inputs=signed, old_protocol_sha256=study["old_protocol_sha256"],
                   plugin_sha256=file_hash(Path(study["plugin"])), rows=rows, paired=pairs,
                   four_wheel_admitted=admitted,
                   scope="Private simulated brake responses. Contact presence, not load or force. "
                         "No arm motion, or evidence of grasp, generalization, or field braking performance."))
    print(json.dumps(dict(four_wheel_admitted=admitted, paired=pairs,
                          rows=[dict(run=r["run"], physics_passed=r["physics_passed"], error=r["error"],
                                     stop_mm=1000*r["stop"]["coast_m"] if r["stop"] else None) for r in rows])),
          flush=True)


def plot(source, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = read(source)
    signed = data["inputs"] | fingerprints([source])
    require_hashes(signed)
    if output.exists():
        raise FileExistsError(output)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.15), layout="constrained", facecolor="#f6f7f4")
    fig.suptitle("Measured downhill stop on the same Gazebo route", fontsize=16, fontweight="bold")
    skipped = []
    for row in data["rows"]:
        mode = "Four-wheel" if row["front_brakes"] else "Rear-only"
        repeat = "A" if row["profile"] == "aimed_plus" else "B"
        if not row["stop"]:
            skipped.append(f"{mode} {repeat}")
            continue
        color = "#116f60" if row["front_brakes"] else "#a04e2e"
        result = row["stop"]
        trace = result["trajectory"]
        style = "-" if repeat=="A" else "--"
        label = f"{mode} {repeat}"
        time = [0., *[r["t"] for r in trace]]
        axs[0].plot(time, [result["entry_mps"], *[r["vx"] for r in trace]], color=color,
                    linestyle=style, linewidth=2, label=label)
        axs[1].plot(time, [0., *[100*r["travel_m"] for r in trace]], color=color,
                    linestyle=style, linewidth=2)
    axs[0].axhline(LINEAR_STOP_MPS, linestyle=":", color="#474c48", label="Settled-speed threshold")
    axs[0].set(ylabel="Forward speed (m/s)", xlabel="Seconds from guarded stop")
    axs[1].set(ylabel="Measured travel after stop command (cm)", xlabel="Seconds from guarded stop")
    axs[0].legend(loc="best", frameon=False, fontsize=9)
    for ax in axs:
        ax.grid(alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
    if skipped:
        fig.supxlabel("No comparable brake trace: "+", ".join(skipped), fontsize=9)
    fig.savefig(output, dpi=175)
    plt.close(fig)
    save(output.with_suffix(".json"), dict(inputs=signed | fingerprints([output]), scope="Original private Gazebo data"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "plot"))
    for key in ("root", "source", "output"):
        parser.add_argument("--"+key, type=lambda value: Path(value).resolve(), required=key=="output")
    args = parser.parse_args()
    if args.command == "audit":
        audit(args.root, args.output)
    else:
        plot(args.source, args.output)
