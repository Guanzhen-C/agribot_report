"""Derive fresh sensor inputs and physical labels from sealed contact-bank receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .contact_protocol import CLOSE_M, OPEN_M, contact_label
from .joint_stations import read, save
from .orchard_contact_bank import PHASES, SCHEMA
from .orchard_contact_truth import closure_summary, geometry
from .stem_match_plan import pose_gap


LABELS = {"bilateral", "partial", "empty", "other_contact"}


def causal(receipt, command):
    with np.load(receipt["path"], allow_pickle=False) as f:
        depth, rgb, joint, front = (int(f[k]) for k in ("depth_ns", "wrist_rgb_ns", "joint_ns", "overview_ns"))
        if ([depth, front] != receipt["matched_ns"] or not 0 <= depth-joint <= 110_000_000 or
                abs(rgb-depth) > 65_000_000 or max(depth, rgb, front) >= command or
                np.max(np.abs(f["joints"][-2:]-OPEN_M)) > .0004):
            raise ValueError("A supposed pre-close observation is not fresh, matched and open")
        return dict(stamp=depth, base=f["base_in_world"].tolist(), tcp=f["tcp_in_base"].tolist(),
                    path=receipt["path"])


def inspect(raw_path, row, setup, shape):
    native = read(Path(row["sensor_file"]))
    if (native["model"] != setup["model"] or native["command_ns"] != row["command_ns"] or
            contact_label(native["contacts"], native["command_ns"], native["model"])["label"] != row["label"]):
        raise ValueError("Contact label differs from native pad messages")
    if read(raw_path)["model"] != setup["model"]:
        raise ValueError("Link stream belongs to a different target")
    link = read(raw_path)
    ramp, = link["ramps"]
    if (not 0 <= ramp["issued_clock_ns"]-native["command_ns"] <= 100_000_000 or
            not np.allclose(ramp["to_jaws_m"], CLOSE_M, atol=1e-9, rtol=0)):
        raise ValueError("The recorded link packets do not surround the native close command")
    camera = [causal(row["frames"][tag]["observation"], native["command_ns"]) for tag in PHASES]
    times = [f["stamp"] for f in camera]
    if (times != sorted(set(times)) or times[-1]-times[0] > 10_000_000_000 or
            any(pose_gap(camera[0]["base"], f["base"])[0] > .008 for f in camera[1:])):
        raise ValueError("The three observations are not fresh views at one parked state")
    state = closure_summary(link["packets"], ramp, shape)
    truth = state["pre_ramp"]
    if not all(face["section_in_xz"] for face in truth["inner_faces"]):
        raise ValueError("The finite stem misses the capture section in a different axis")
    return dict(camera=camera, measured_mm=1000*truth["intercept_m"][1],
                physical_capture_limit_mm=1000*state["ideal_lateral_allowance_m"],
                receipt_gap_ms=state["open_to_ramp_ms"], label=row["label"],
                post_relative_y_mm=1000*state["post_socket_excursion_m"][1],
                link_file=str(raw_path), pad_file=row["sensor_file"])


def audit(root, output):
    lock = root/"protocol.json"
    protocol = read(lock)
    if protocol["schema"] != SCHEMA:
        raise ValueError("Expected the frozen contact-bank acquisition")
    require_hashes(protocol["inputs"])
    inputs = protocol["inputs"] | fingerprints([lock, Path(__file__)])
    rows = []
    stats = {fold: Counter() for fold in protocol["groups"]}
    for job in protocol["jobs"]:
        directory = root/job["id"]
        ledger = root/"attempts"/(job["id"]+".json")
        received = {}
        c = stats[job["split"]]
        c["stations"] += 1
        if ledger.is_file():
            attempt = read(ledger)
            require_hashes(attempt["inputs"])
            if attempt["job"] != job or job["tree"] not in protocol["groups"][job["split"]]:
                raise ValueError("The physical acquisition did not use the locked job")
            inputs |= attempt["inputs"] | fingerprints([ledger])
            c["completed_stations"] += attempt["code"] == 0
            c["attempted_stations"] += 1
            for record in map(Path, attempt["receipts"]):
                val = read(record)
                i = val["index"]
                if i in received or any(val[k] != v for k, v in job["probes"][i].items()):
                    raise ValueError("Contact sample did not follow the frozen intervention")
                received[i] = record, val
        if received:
            setup = read(directory/"setup.json")
            if setup["job"] != job or setup["physical_can"] is not False:
                raise ValueError("Expected a software-only setup bound to the locked tree and park")
            shape = geometry(directory/"scene/world.sdf", setup["model"])
            if shape != setup["pad_geometry"]:
                raise ValueError("Logged closure geometry does not describe the generated model")
        for probe in job["probes"]:
            i = probe["index"]
            info = dict(tree=job["tree"], fold=job["split"], site=job["site"], station=job["id"], index=i)
            c["scheduled"] += 1
            if i not in received:
                c["not_measured"] += 1
                rows.append(info | dict(status="not_measured"))
                continue
            path, row = received[i]
            if row["site"] != job["site"] or row["model"] != setup["model"]:
                raise ValueError("Wrong physical stem or tree")
            verified = {row["links"]: row["links_sha256"]} | {
                k["observation"]["path"]:k["observation"]["sha256"] for k in row["frames"].values()}
            verified |= row.get("source_sha256", {})
            require_hashes(verified)
            inputs |= verified
            c[row["label"]] += 1
            info |= dict(receipt=str(path), label=row["label"])
            if row["label"] not in LABELS:
                rows.append(info | dict(status="closure_unavailable", error=row.get("error")))
                continue
            try:
                evidence = inspect(Path(row["links"]), row, setup, shape)
            except ValueError as error:
                c["geometry_or_causality_unavailable"] += 1
                rows.append(info | dict(status="geometry_or_causality_unavailable", error=str(error)))
                continue
            c["usable"] += 1
            c["three_view_"+row["label"]] += 1
            rows.append(info | evidence | dict(status="usable"))
    require_hashes(inputs)
    save(output, dict(schema=SCHEMA, inputs=inputs, groups=protocol["groups"], counts=stats, rows=rows,
                      scope="Parked contact qualification, not a VLA closure permission or a completed harvest. "
                            "Original two-pad outcome and simulator-derived pose are labels only."))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output"):
        p.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    args = p.parse_args()
    audit(args.root, args.output)
