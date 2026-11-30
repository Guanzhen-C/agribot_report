"""Compare signed VLA checkpoints on identical raw, held-orchard inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .continuous_chunk import EXECUTE_STEPS, MAX_CAMERA_AGE_NS, MAX_JOINT_AGE_NS, MAX_STEREO_SKEW_NS, integrate
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .native_joint_policy_wire import check_certificate
from .paper.approach_capture import fingerprints, require_hashes
from .paper.audit_held_route_candidate_coverage import CLOSE_M, JAW_M, error_vector, useful
from .paper.audit_orchard_approach_progress import registered_point
from .paper.joint_stations import read, save
from .wrist_conditioned_native_actor import SCHEMA, WristConditionedNativeVLA


BATCHES = (3, 5, 8, 12, 20, 40, 60, 80)
SEEDS = (65021, 65022, 65023, 65024)


def observations(folder):
    imagery, joints, pins = [], [], {}
    for batch in BATCHES:
        path = folder/f"chunk_{batch:04d}.npz"
        with np.load(path, allow_pickle=False) as frame:
            time = int(frame["sampled_ns"])
            raw = folder/"panorama_sources"/f"{time}.npz"
            with np.load(raw, allow_pickle=False) as rgb:
                stamps = [int(s) for s in rgb["stamps_ns"]]
                sources = np.stack([rgb["wrist"], optics.project({s: rgb[s] for s in optics.CAMERA_YAW})])
            if (len(stamps) != 4 or max(stamps)-min(stamps) > MAX_STEREO_SKEW_NS or
                    any(not 0 <= time-s <= MAX_CAMERA_AGE_NS for s in stamps) or
                    not 0 <= time-int(frame["joint_ns"]) <= MAX_JOINT_AGE_NS or
                    frame["camera_ns"].tolist() != [stamps[0], min(stamps[1:])] or
                    not np.array_equal(sources, frame["observations"])):
                raise ValueError("Require the original four image exposures and causal measured joints")
            imagery.append(sources)
            joints.append(np.r_[frame["measured"], frame["joints"][:6]])
        pins |= fingerprints([raw, path])
    return np.stack(imagery), np.stack(joints), pins


@torch.inference_mode()
def sample(actor, images, states, target, axis):
    rows = []
    for seed in SEEDS:
        decisions = actor.predict_native(images, states, [PROMPT]*len(states),
                                          generator=torch.Generator().manual_seed(seed))
        for frame, (s, (actions, path, _)) in enumerate(zip(states, decisions, strict=True)):
            check_certificate(actor.native, s, actions, path)
            start = error_vector(s[:8], target, axis)
            ends = error_vector(integrate(s[:8], actions)[:EXECUTE_STEPS], target, axis)
            near = (ends[:, 0] <= CLOSE_M) & (ends[:, 1] <= 25.)
            rows.append(dict(batch=BATCHES[frame], seed=seed, initial=start.tolist(), prefix=ends.tolist(),
                useful=bool(useful(start, ends[-1])),
                false_close=bool((~near & (ends[:, 2] <= JAW_M)).any()),
                close_and_aligned=bool((near & (ends[:, 2] <= JAW_M)).any())))
    useful_count = sum(r["useful"] for r in rows)
    delta = np.array([np.asarray(r["initial"]) - r["prefix"][-1] for r in rows])
    result = dict(approaches=useful_count, trials=len(rows), distance_gain_mm=float(np.median(delta[:,0])*1000.),
                  axis_gain_deg=float(np.median(delta[:,1])), false_close=sum(r["false_close"] for r in rows),
                  close_and_aligned=sum(r["close_and_aligned"] for r in rows))
    return dict(counts=result, samples=rows)


def run(a):
    proof = read(a.alignment)
    site, held_tree, original = proof["site"], proof["held_tree"], proof["teacher"]
    manifest = read(a.training)
    if (not any(r["tree"] == held_tree and r["site"] == site for r in manifest["rows"]) or
            any(r["tree"] == held_tree and r["split"] == "train" for r in manifest["rows"])):
        raise ValueError("The archived orchard tree must remain independent of all training")
    comparison, = [r for r in proof["comparisons"] if r["run"] == str(a.route)]
    if comparison["issued"] < max(BATCHES):
        raise ValueError("The held run must have reached all predeclared observation frames")
    case = a.route/"episodes"/site
    terminal = case/"route_stop_result.json"
    base = read(terminal)["parked_base_in_world"]
    target = registered_point(original["tcp"][:3], original["base"], base)
    orientation = Rotation.from_quat(base[3:]).inv()*Rotation.from_quat(original["base"][3:])
    axis = (orientation*Rotation.from_quat(original["tcp"][3:])).apply([0.,1.,0.])
    images, measured, capture = observations(case)
    verified = fingerprints([a.alignment, a.training, a.urdf, terminal, Path(__file__)])
    inputs = proof["inputs"] | verified | capture
    actor = WristConditionedNativeVLA("cpu", JointLayout.from_document(manifest["layout"]), a.urdf)
    results = {}
    for label, fit in (("before", a.before), ("after", a.after)):
        params = read(fit)["results"][TCP_AND_JOINTS]
        protocol = fit.parent/"protocol.json"
        sources = read(protocol)["inputs"]
        if (sources.get(str(a.training)) != verified[str(a.training)] or
                params["mounted_urdf_sha256"] != verified[str(a.urdf)] or
                params["wrist_readiness_context"] != SCHEMA or
                any(inputs[k] != sources[k] for k in inputs.keys() & sources.keys())):
            raise ValueError("The compared model must share the original plant, observations and held tree split")
        weights = {params["weights"]: params["weights_sha256"]}
        require_hashes(weights)
        inputs |= sources | weights | fingerprints([fit, protocol])
        actor.restore(Path(params["weights"]))
        actor.policy.eval()
        results[label] = sample(actor, images, measured, target, axis)
    require_hashes(inputs)
    save(a.output, dict(site=site, batches=BATCHES, seeds=SEEDS, results=results, inputs=inputs,
                        scope="No actuation, no collision approval; the physical reference scores after model inference."))
    print(json.dumps({k: r["counts"] for k, r in results.items()}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("alignment", "route", "training", "urdf", "before", "after", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
