"""Fine-tune the existing Lite6 SmolVLA on verified, corrected orchard demonstrations."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from continuous_pick_audit import MAX_CONTACT_DRIFT_M, MAX_PAUSE_S, MIN_STEM_VISIBLE_FRACTION
from export_teacher_windows import has_motion
from grip_audit import MAX_REVERSAL_M, MAX_STEP_M
from visual_batch import HORIZON, PERIOD_NS, read, write


def accepted(item):
    if item.get("status") != "accepted" or item.get("gripper", {}).get("custody_model") != "measured_stem_contact":
        return False
    timing, grip, wrist = (item[key] for key in ("timing", "grip_stability", "stem_custody"))
    return (timing["max_pause_s"] <= MAX_PAUSE_S and grip["max_reversal_m"] <= MAX_REVERSAL_M
            and grip["max_step_m"] <= MAX_STEP_M and wrist["max_contact_drift_m"] <= MAX_CONTACT_DRIFT_M
            and wrist["wrist_frames"] >= 5
            and wrist["wrist_frames_on_stem"] / wrist["wrist_frames"] >= MIN_STEM_VISIBLE_FRACTION)


def corpus(primary, supplemental):
    from experiments.apple_vision_rl.continuous_dataset import read_windows, sha256

    index = read(primary)
    if index["status"] != "finished":
        raise ValueError("Use a finalized primary capture index")
    all_items = [item for item in index["attempts"] if accepted(item)]
    mapping = read(supplemental / "progress.json")["replacements"]
    recovered = supplemental / "recovered_admissions.json"
    restorations = {row["archive"]: row for row in read(recovered)} if recovered.is_file() else {}
    trees = {row["site"]: row["tree"] for row in index["attempts"]}
    for row in mapping:
        archive = Path(row["new"])
        if archive.parent == primary.parent:
            continue
        item = restorations.get(str(archive)) or read(archive / "admission.json")
        # Direct validation captures use the same physical audit but have no batch status row.
        if archive.parent == primary.parent.parent and archive.name.startswith("validation-"):
            actual = read(archive / "result.json")["teacher_capture"]["site"]
            item = item | dict(status="accepted", archive=str(archive), site=actual, tree=trees[actual])
        if not accepted(item) or item["site"] != row["site"]:
            raise ValueError(f"Replacement has no matching capture admission at {archive}")
        all_items.append(item)

    records, digests = [], set()
    for row in all_items:
        archive = Path(row["archive"]).resolve(strict=True)
        fingerprints = row["hashes"]
        sample_file = str(Path(row["raw"]) / "samples.jsonl")
        digest = fingerprints[sample_file]
        if digest in digests:
            continue
        if any(sha256(archive / name) != value for name, value in fingerprints.items()):
            raise ValueError(f"Recorded evidence has changed in {archive}")
        windows, stats = read_windows(archive / row["raw"], HORIZON)
        if stats != row["stats"] or row["tree"] != trees[row["site"]]:
            raise ValueError(f"The dataset no longer matches its admission at {archive}")
        moving = [window for window in windows if has_motion(window.actions)]
        if not moving:
            raise ValueError(f"No movement remains at {archive}")
        result = read(archive / "result.json")
        records.append(dict(site=row["site"], tree=row["tree"], archive=str(archive),
                            reference=row.get("reference"), instruction=row["instruction"],
                            proof=fingerprints, windows=moving, stats=stats,
                            grip=result["grip"]["sim_s"], detach=result["detach"]["sim_s"],
                            release=result["release_command_sim_s"]))
        digests.add(digest)
    return records


def phase(record, window):
    t = window.stamp_ns / 1e9
    end = t + HORIZON * PERIOD_NS / 1e9
    if t < record["release"] + .18 and end >= record["release"] + .15:
        return "open"
    if t < record["grip"] + .10 and end >= record["grip"] - .55:
        return "close"
    if t < record["detach"] + .10 and end >= record["grip"] + .10:
        return "pull"
    if t < record["grip"]:
        return "approach"
    return "carry" if t < record["release"] else "stow"


def grounded_corpus(initial, recovery_index):
    from PIL import Image
    from experiments.apple_vision_rl.continuous_dataset import letterbox, read_windows, sha256

    registration = read(initial)
    dataset = Path(registration["dataset"])
    weights = Path(registration["weights"])
    for path, digest in ((dataset, registration["dataset_sha256"]), (weights, registration["weights_sha256"])):
        if sha256(path) != digest:
            raise ValueError(f"The original registered artifact has changed at {path}")
    original = read(dataset)
    split = {part: list(original[part]) for part in ("train", "validation")}
    withheld = {row["tree"] for row in split["validation"]}
    recoveries = [] if recovery_index is None else read(recovery_index)["attempts"]
    for row in recoveries:
        if not accepted(row):
            continue
        archive = Path(row["archive"])
        audit = read(archive / "result.json")
        prelude = audit["policy_test"]
        if (row["tree"] in withheld or prelude["checkpoint_sha256"] != registration["weights_sha256"]
                or prelude["issued_chunks"] < 1 or prelude.get("physical")):
            raise ValueError(f"Invalid recovery input at {archive}")
        split["train"].append(dict(site=row["site"], tree=row["tree"], archive=str(archive),
                                   reference=row["reference"], instruction=row["instruction"], proof=row["hashes"],
                                   stats=row["stats"], grip=audit["grip"]["sim_s"], detach=audit["detach"]["sim_s"],
                                   release=audit["release_command_sim_s"], recovery_start=audit["recovery_start_sim_s"]))

    for group in split.values():
        for row in group:
            archive = Path(row["archive"])
            raw = Path("continuous") / row["site"]
            for name in (Path("result.json"), raw / "samples.jsonl"):
                if sha256(archive / name) != row["proof"][str(name)]:
                    raise ValueError(f"Changed capture evidence at {archive / name}")
            windows, stats = read_windows(archive / raw, HORIZON)
            if stats != row["stats"]:
                raise ValueError(f"Recording no longer matches its admission at {archive}")
            row["windows"] = [window for window in windows if has_motion(window.actions)]
            result = read(archive / "result.json")
            visual = next(w for w in reversed(result["wrist"]) if w.get("target") is not None)
            detected = min(result["overview"], key=lambda r: np.linalg.norm(np.asarray(r["point"]) - visual["nominal"]))
            if not np.allclose(detected["point"], visual["nominal"], atol=1e-7, rtol=0.):
                raise ValueError(f"The demonstrated fruit lacks a matching body camera detection at {archive}")
            image_file = archive / f"overview_{detected['camera']}.npz"
            with np.load(image_file) as frame:
                overview = letterbox(Image.fromarray(frame["rgb"]))
            row.update(goal_input=(np.asarray(detected["point"]), overview), body_rgbd_goal=detected,
                       body_camera_file=str(image_file), body_camera_sha256=sha256(image_file))
    return split, weights


@lru_cache(maxsize=768)
def wrist_frame(path):
    from experiments.apple_vision_rl.continuous_dataset import image_for

    return image_for(path)


def assemble_grounded(selected):
    windows, prompts, goals, overviews = zip(*selected, strict=True)
    views = np.stack([(wrist_frame(w.tracks[0]), overview) for w, overview in zip(windows, overviews, strict=True)])
    return views, np.column_stack(([w.measured for w in windows], goals)), list(prompts), np.stack([w.actions for w in windows])


def fit(args):
    from experiments.apple_vision_rl.continuous_chunk import MAX_GAP_M, MAX_STEP_M, MAX_STEP_RAD, SCHEMA
    from experiments.apple_vision_rl.continuous_dataset import sha256
    from experiments.apple_vision_rl.continuous_smolvla import BASE_REVISION, ContinuousSmolVLA
    from experiments.apple_vision_rl.fit_continuous_smolvla import assemble, evaluate

    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "dataset.json"
    status = args.output / "progress.json"
    write(status, dict(status="validating_data"))
    rng = np.random.default_rng(37)
    goal_conditioned = args.initial_fit is not None
    if goal_conditioned:
        split, initial_weights = grounded_corpus(args.initial_fit, args.recovery_index)
        records = split["train"] + split["validation"]
        trees = sorted({row["tree"] for row in records})
        reserved = {row["tree"] for row in split["validation"]}
    else:
        records = corpus(args.primary, args.supplemental)
        trees = sorted({row["tree"] for row in records})
        if len(trees) < 8:
            raise ValueError("Too few distinct trees to isolate a validation group")
        reserved = set(rng.choice(trees, max(4, len(trees)//5), replace=False).tolist())
        split = {part: [r for r in records if (r["tree"] in reserved) == (part == "validation")]
                 for part in ("train", "validation")}
    assemble_batch = assemble_grounded if goal_conditioned else assemble
    cameras = ["wrist", "target_body_rgb"] if goal_conditioned else ["wrist", "right_overview"]
    spec = {part: [dict({k: value for k, value in r.items() if k not in {"windows", "goal_input"}},
                       moving_windows=len(r["windows"]))
                   for r in group] for part, group in split.items()}
    write(source, dict(schema=SCHEMA, horizon=HORIZON, camera_order=cameras,
                       train=spec["train"], validation=spec["validation"]))

    pools = defaultdict(lambda: defaultdict(list))
    for row in split["train"]:
        for window in row["windows"]:
            stage = phase(row, window)
            entry = (window, row["instruction"], *row.get("goal_input", ()))
            pools[stage][row["tree"]].append(entry)
            if (stage == "approach" and "recovery_start" in row
                    and window.stamp_ns / 1e9 <= row["recovery_start"] + 8.):
                pools["recovery"][row["tree"]].append(entry)
    groups = ("approach", "approach", "close", "pull", "carry", "carry", "open", "stow")
    if "recovery" in pools:
        groups += ("recovery", "approach", "recovery", "approach")
    if set(pools) != set(groups):
        raise ValueError(f"Training motion stages are missing: {set(groups) - set(pools)}")
    print(json.dumps(dict(episodes=len(records), trees=len(trees), training_episodes=len(split["train"]),
                          validation_episodes=len(split["validation"]), validation_trees=sorted(reserved),
                          moving_windows=sum(len(r["windows"]) for r in records),
                          phase_windows={stage: sum(map(len, items.values())) for stage, items in pools.items()})),
          flush=True)
    model = ContinuousSmolVLA("cuda", HORIZON, goal_conditioned=goal_conditioned)
    if goal_conditioned:
        model.restore(initial_weights, initialize_goal=True)
    optimizer = torch.optim.AdamW(model.actor.weights.values(), lr=args.learning_rate, fused=True)
    history, best, selected_step = [], None, None
    checkpoint = args.output / "continuous_smolvla.safetensors"
    began = time.monotonic()

    def score(step, loss):
        nonlocal best, selected_step
        measures = evaluate(model, split["validation"], 1, bound_aperture=True, assemble_batch=assemble_batch)
        entry = dict(step=step, loss=loss, wall_seconds=time.monotonic()-began, **measures)
        history.append(entry)
        # Compare action errors as fractions of the controller's movement ranges.
        rank = (measures["rejected_prefixes"] / measures["windows"]
                + measures["translation_error_mm"] / (1000. * MAX_STEP_M)
                + measures["rotation_error_deg"] / np.rad2deg(MAX_STEP_RAD)
                + measures["gap_error_mm"] / (1000. * MAX_GAP_M))
        if step and (best is None or rank < best):
            best = rank
            selected_step = step
            temporary = checkpoint.with_name("checkpoint.tmp.safetensors")
            model.checkpoint(temporary)
            temporary.replace(checkpoint)
        print(json.dumps(entry, allow_nan=False), flush=True)
        write(status, dict(status="finished" if step == args.steps else "training", step=step,
                           total_steps=args.steps, history=history, selected_step=selected_step,
                           checkpoint=str(checkpoint) if checkpoint.is_file() else None))

    score(0, None)
    for step in range(1, args.steps + 1):
        model.policy.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for j in range(args.accumulate):
            group = pools[groups[((step-1)*args.accumulate+j) % len(groups)]]
            choices = group[int(rng.choice(sorted(group)))]
            item = choices[int(rng.integers(len(choices)))]
            loss = model.train_loss(*assemble_batch([item]))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite continuous imitation loss")
            (loss/args.accumulate).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(model.actor.weights.values(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step in (1, 32, args.steps) or step % args.eval_every == 0:
            score(step, float(np.mean(losses)))
        elif step % 10 == 0:
            print(json.dumps(dict(step=step, training_loss=float(np.mean(losses)),
                                  cuda_peak_mib=round(torch.cuda.max_memory_allocated()/1024**2))),
                  flush=True)
    write(args.output / "fit.json", dict(schema=SCHEMA, horizon=HORIZON, base_revision=BASE_REVISION,
                                         weights=str(checkpoint), weights_sha256=sha256(checkpoint),
                                         dataset=str(source), dataset_sha256=sha256(source), history=history,
                                         selected_step=selected_step, validation_aperture_bounded=True,
                                         goal_conditioned=goal_conditioned))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("primary", "supplemental", "output"):
        parser.add_argument(f"--{key}", required=key == "output", type=lambda value: Path(value).resolve())
    parser.add_argument("--initial-fit", type=lambda value: Path(value).resolve(),
                        help="Fine-tune the visual-goal actor from a registered RGB checkpoint")
    parser.add_argument("--recovery-index", type=lambda value: Path(value).resolve())
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.e-4)
    args = parser.parse_args()
    if args.initial_fit is None and (args.primary is None or args.supplemental is None or args.recovery_index):
        parser.error("Supply the original two capture sources or a registered --initial-fit for recovery training")
    if min(args.steps, args.accumulate, args.eval_every) < 1 or not 0 < args.learning_rate <= .01:
        parser.error("Use positive step and batch counts and learning rate at most 0.01")
    sys.path.insert(0, str(args.report))
    torch.manual_seed(37)
    torch.set_num_threads(2)
    fit(args)


if __name__ == "__main__":
    main()
