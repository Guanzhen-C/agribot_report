"""Record full original-orchard demonstrations after a measured near-limit wrist start."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed, sha256
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from . import collect_pinch_pose_variants as pinch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-physical-staged-sixth-axis-recovery-v1"


def gap(q, arm):
    angles = np.asarray(q)[..., :6]
    return np.minimum(angles-arm.lower, arm.upper-angles)


def variants(arm, rows, point, grip):
    choices = []
    for tick, row in rows.items():
        q = np.asarray(row["measured_joints"])
        distance = float(np.linalg.norm(np.asarray(row["measured"][:3])-point))
        wrapped = (q[5]+np.pi)%(2*np.pi)-np.pi
        if (not .055 <= distance <= .15 or not .31 <= abs(wrapped) <= 1.05 or
                not 300_000_000 <= grip-tick <= 12_500_000_000 or q[-2:].sum() < .015 or
                not age_allowed(row, "feedback_ns", MAX_JOINT_AGE_NS) or gap(q, arm).min() < .035):
            continue
        choices.append((max(0., distance-.085)*10.+abs(abs(wrapped)-.54), tick, q, wrapped))
    for _, stamp, q, wrapped in sorted(choices, key=lambda x: (x[0], x[1]))[:12]:
        tip, ref = arm.pose(q[:6])
        options = []
        sign = -np.sign(wrapped)
        for margin, lateral in ((.050, .008), (.035, -.007), (.065, .009)):
            seed = q[:6].copy()
            seed[5] = arm.upper[5]-margin if sign > 0 else arm.lower[5]+margin
            nearby = []
            for axis in (1, 2, 3, 4):
                for step in (-.034, -.022, -.014, .014, .022, .034):
                    at = seed.copy()
                    at[axis] += step
                    target, roll = arm.pose(at)
                    local = ref.inv().apply(target-tip)
                    spin = float((ref.inv()*roll).magnitude())
                    if (gap(at, arm).min() < .023 or not .005 <= np.linalg.norm(local) <= .014 or
                            not .26 < spin < 1.08):
                        continue
                    score = np.linalg.norm(local - np.array([lateral, 0., 0.]))
                    nearby.append((score, dict(joints=at.tolist(), offset_m=float(local[0]),
                        displacement_m=local.tolist(), roll_deg=float(np.degrees(spin)*sign), wrist_margin_mrad=1000.*margin)))
            if nearby:
                options.append(min(nearby, key=lambda x: x[0])[1])
        if options:
            return stamp, q, options
    raise ValueError("No geometrically plausible original open pose with the registered sixth-axis reserve")


def register(a):
    manifest = read(a.manifest)
    blocked = {r["tree"] for r in manifest["rows"] if r["split"] != "train"}
    training = {(r["site"], r["tree"]) for r in manifest["rows"] if r["split"] == "train"}
    pins = fingerprints([a.manifest, a.observer, a.fixed_plugin, a.urdf, Path(__file__), Path(pinch.__file__)])
    tasks, skipped, base = [], [], None
    for proof in a.proof:
        p = read(proof)
        root = proof.parent
        path = root.parents[1]/"protocol.json"
        registry = read(path)
        trial, = [r for r in registry["tasks"] if r["key"] == root.name]
        site, tree = p["site"], p["tree"]
        if ((site, tree) not in training or tree in blocked or any(c["tree"] == tree for c in tasks) or
                (site, tree) != (trial["site"], trial["tree"]) or p["complete_route"] or len(p["tray_witnesses"]) < 5):
            raise ValueError("Require distinct original training trees with qualified fixed parked demonstrations")
        if base is None:
            base = registry
        if any(registry[k] != base[k] for k in ("source", "bench")):
            raise ValueError("Do not mix orchard worlds or stem physics")
        physical, urdf = root/"physical_pick.json", root/"scene/vehicle.urdf"
        picked = read(physical)
        if picked["site"] != site or picked["break_event"]["sim_s"] != p["break_sim_s"] or sha256(urdf) != pins[str(a.urdf)]:
            raise ValueError("Original physical fruit and arm geometry must match")
        tape = Path(p["episode"])/"samples.jsonl"
        require_hashes(p["signed"])
        rows = index_frames(tape)
        grip = round(picked["grip"]["sim_s"]*1.e9)
        anchor = max((r for tick, r in rows.items() if 0 <= grip-tick <= 125_000_000 and
                      age_allowed(r, "feedback_ns", MAX_JOINT_AGE_NS)), key=lambda r: r["feedback_ns"])
        aim = np.asarray(anchor["measured"][:3])
        arm = NativeChunk(urdf).arm
        try:
            stamp, q, options = variants(arm, rows, aim, grip)
        except ValueError as error:
            skipped.append(dict(site=site, reason=str(error)))
            continue
        spec = pinch.visited.physical.witnessed_reference(Path(trial["reference"]), Path(base["bench"]))
        expected = pinch.visited.stock.offset(spec["park"], trial["offset"])
        if spec["site"] != site or not np.allclose(expected, trial["park"], rtol=0., atol=1.e-6):
            raise ValueError("The exact original fruit and qualified parked base are mandatory")
        tasks.append(trial | dict(key=f"{site}_sixth_reserve", seed=dict(site=site, source=str(physical),
            source_urdf=str(urdf), source_stamp_ns=stamp, joints=q.tolist()), variants=options))
        pins |= p["signed"] | registry["inputs"] | fingerprints([proof, path, tape, physical, urdf])
    if base is None or len(tasks) < 3:
        raise ValueError(f"Need at least three independently registered original training trees: {skipped}")
    require_hashes(pins)
    a.root.mkdir(parents=True, exist_ok=False)
    save(a.root/"protocol.json", base | dict(schema=pinch.visited.stock.SCHEMA, inputs=pins, tasks=tasks,
        fixture=str(a.fixed_plugin), observer=str(a.observer), reserve_schema=SCHEMA, skipped=skipped,
        scope="Deliberately staged first pose in the private simulator, not an actual prior VLA state. "
              "Original teacher paths and real opposed grip, break and tray only after the observed correction."))
    print(json.dumps(dict(sites=[t["site"] for t in tasks],
          options={t["site"]: [k["wrist_margin_mrad"] for k in t["variants"]] for t in tasks}, skipped=skipped)), flush=True)


def worker(a):
    initial_verify = pinch.visited.verify

    def checked(folder, trial):
        receipt = initial_verify(folder, trial)
        urdf = folder/"scene/vehicle.urdf"
        arm = NativeChunk(urdf).arm
        stage, correction = (folder/x for x in ("visited_stage.json", "joint_pose_correction.json"))
        start, end = map(read, (stage, correction))
        a0, b = gap(start["joints"], arm), gap(end["terminal_joints"], arm)
        track = Path(receipt["episode"])/"samples.jsonl"
        q = [r["measured_joints"] for t, r in index_frames(track).items() if start["ready_ns"] <= t <= end["stamp_ns"]]
        if (len(q) < 4 or not .022 <= a0[5] < .086 or b[5]-a0[5] < .14 or
                min(a0.min(), b.min(), gap(q, arm).min()) < .020):
            raise ValueError("Require physically observed original-margin restoration without crossing the live margin")
        extra = fingerprints([stage, correction, track, Path(__file__)])
        return receipt | dict(signed=receipt["signed"] | extra, original_wrist_reserve=dict(schema=SCHEMA,
            start_rad=float(a0[5]), end_rad=float(b[5]), observed_min_rad=float(gap(q, arm).min()),
            start_ns=start["ready_ns"], end_ns=end["stamp_ns"], observations=len(q)))

    with patch.object(pinch.visited, "verify", checked):
        pinch.worker(a)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "worker", "campaign"))
    for k in ("root", "manifest", "observer", "fixed-plugin", "urdf"):
        parser.add_argument("--"+k, type=lambda s: Path(s).resolve(), required=k == "root")
    parser.add_argument("--proof", action="append", type=lambda s: Path(s).resolve(), default=[])
    parser.add_argument("--key")
    args = parser.parse_args()
    if args.mode == "campaign":
        with patch.object(pinch, "__spec__", __spec__):
            pinch.campaign(args)
    else:
        (register if args.mode == "register" else worker)(args)
