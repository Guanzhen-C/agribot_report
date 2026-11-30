"""Measure causal action history guidance using LeRobot's native SmolVLA RTC."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .continuous_chunk import (EXECUTE_STEPS, HORIZON, MAX_GAP_M, PERIOD_NS, denormalize_actions,
                               integrate, normalize_actions, relative_actions, safe_actions)
from .continuous_dataset import images_for, read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA
from .fit_continuous_launch_balance import PROMPT
from .retimed_continuous_study import read, verify, write


OVERLAP = 5
GUIDANCE_WEIGHT = 2.5
ALIGN_M, ALIGN_RAD, ALIGN_JAW_M = .025, .15, .0025


def previous_tail(earlier, actions, current, consumed):
    if type(consumed) is not int or not 1 <= consumed <= EXECUTE_STEPS:
        return None
    input_actions = np.asarray(actions, dtype=float).copy()
    if input_actions.shape != (HORIZON, 7):
        raise ValueError("Keep the native continuous chunk contract")
    input_actions[:, 6] = np.clip(input_actions[:, 6], 0., MAX_GAP_M)
    try:
        path = integrate(earlier, input_actions[:consumed+OVERLAP])
        confirmed = path[consumed-1]
        angle = (Rotation.from_quat(current[3:7])*Rotation.from_quat(confirmed[3:7]).inv()).magnitude()
        if (np.linalg.norm(current[:3]-confirmed[:3]) > ALIGN_M or angle > ALIGN_RAD or
            abs(current[7]-confirmed[7]) > ALIGN_JAW_M):
            return None
        return safe_actions(relative_actions(current, path[consumed:]))
    except ValueError:
        return None


def setup(actor):
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    actor.policy.config.rtc_config = RTCConfig(enabled=True, max_guidance_weight=GUIDANCE_WEIGHT, execution_horizon=OVERLAP)
    actor.policy.init_rtc_processor()


def infer(actor, images, measured, seed, tail=None):
    generator = torch.Generator().manual_seed(seed)
    if tail is None:
        return actor.predict(images[None], measured[None], [PROMPT], generator=generator)[0]
    shape = (1, HORIZON, actor.policy.config.max_action_dim)
    device = actor.actor.device
    noise = torch.randn(shape, generator=generator).to(device)
    tensor = torch.from_numpy(normalize_actions(tail)[None]).to(device)
    batch = actor.batch(images[None], measured[None], [PROMPT])
    with actor.actor.autocast():
        actions = actor.policy.predict_action_chunk(batch, noise=noise, prev_chunk_left_over=tensor,
            execution_horizon=len(tail), inference_delay=0)
    value = denormalize_actions(actions.float().cpu().numpy())[0]
    if value.shape != (HORIZON, 7):
        raise ValueError("Native RTC changed the SmolVLA action representation")
    return value


def pair_windows(windows, maximum):
    stamps = {w.stamp_ns: w for w in windows}
    pairs = [(stamps[w.stamp_ns-EXECUTE_STEPS*PERIOD_NS], w) for w in windows
             if w.stamp_ns-EXECUTE_STEPS*PERIOD_NS in stamps]
    if not pairs:
        raise ValueError("Chronological replay needs consecutive measured receding-anchor views")
    indices = np.linspace(0, len(pairs)-1, min(maximum,len(pairs)),dtype=int)
    return [pairs[i] for i in indices]


def metric(anchor, actual, expected, tail):
    prefix = actual[:EXECUTE_STEPS].copy()
    prefix[:, 6] = np.clip(prefix[:, 6], 0., MAX_GAP_M)
    target = integrate(anchor, expected[:EXECUTE_STEPS])
    try:
        path = integrate(anchor, prefix)
    except ValueError:
        return dict(safe=False, endpoint_mm=160., rotation_mrad=1000., prefix_deviation_mm=None)
    angle = (Rotation.from_quat(path[-1, 3:7])*Rotation.from_quat(target[-1,3:7]).inv()).magnitude()
    previous_path = integrate(anchor, tail[:EXECUTE_STEPS])
    change = np.linalg.norm(path[:, :3]-previous_path[:, :3],axis=1)
    return dict(safe=True, endpoint_mm=float(np.linalg.norm(path[-1,:3]-target[-1,:3])*1000.),
                rotation_mrad=float(angle*1000.), prefix_deviation_mm=float(np.mean(change)*1000.),
                jaw_mm=float(np.mean(np.abs(path[:,7]-target[:,7]))*1000.))


def run(a):
    meta = read(a.fit)["results"][a.weights]
    weights = Path(meta["weights"])
    pins = {str(weights): meta["weights_sha256"], str(a.fit): sha256(a.fit), str(Path(__file__).resolve()): sha256(Path(__file__))}
    cohorts = []
    for folder in a.tape:
        meta = read(folder/"recording.json")
        if not meta["terminal_hold_observed"]:
            raise ValueError("Keep replay trials confined to completed real Gazebo camera recordings")
        windows, _ = read_windows(folder,HORIZON)
        selected = pair_windows(windows, a.pairs)
        images = {p for pair in selected for w in pair for p in w.tracks}
        pins |= {str(p):sha256(p) for p in images | {folder/"recording.json", folder/"samples.jsonl"}}
        cohorts.append((folder.name,selected))
    verify(pins)
    if len({k for k,_ in cohorts}) != len(cohorts):
        raise ValueError("Use disjoint named source recordings")
    actor = ContinuousSmolVLA(a.device)
    actor.restore(weights)
    setup(actor)
    results = {}
    for name,pairs in cohorts:
        rows, refused = [], 0
        for i,(previous,next_) in enumerate(pairs):
            first = infer(actor,images_for(previous),previous.measured,90137+2*i)
            tail = previous_tail(previous.measured,first,next_.measured,EXECUTE_STEPS)
            if tail is None:
                refused += 1
                continue
            images = images_for(next_)
            base = infer(actor,images,next_.measured,90138+2*i)
            guided = infer(actor,images,next_.measured,90138+2*i,tail)
            row = dict(source_ns=previous.stamp_ns, current_ns=next_.stamp_ns, prior=first.tolist(), guide=tail.tolist())
            for label,candidate in (("base",base),("rtc",guided)):
                row[label] = metric(next_.measured,candidate,next_.actions,tail) | dict(actions=candidate.tolist())
            rows.append(row)
        averaged = {}
        for label in ("base","rtc"):
            group = [r[label] for r in rows]
            averaged[label] = dict(safe=sum(r["safe"] for r in group), **{
                key: float(np.mean(values)) if (values := [r[key] for r in group if r.get(key) is not None]) else None
                for key in ("endpoint_mm","rotation_mrad","prefix_deviation_mm","jaw_mm")})
        results[name] = dict(compatible=len(rows), rejected_by_feedback=refused, statistics=averaged, records=rows)
        print(json.dumps(dict(episode=name, compatible=len(rows), rejected=refused, statistics=averaged),allow_nan=False),flush=True)
    verify(pins)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write(a.output,dict(inputs=pins, history_gates=dict(m=ALIGN_M,rad=ALIGN_RAD,jaw_m=ALIGN_JAW_M),
        overlap=OVERLAP, guidance_weight=GUIDANCE_WEIGHT, results=results,
        scope="Offline same-observation pairing, never an actual actuation or safety certificate."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s: Path(s).resolve()
    p.add_argument("--fit",type=path,required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--tape",action="append",type=path,required=True)
    p.add_argument("--output",type=path,required=True)
    p.add_argument("--pairs",type=int,choices=range(8,161),default=54,metavar="8..160")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    torch.set_num_threads(2)
    run(p.parse_args())
