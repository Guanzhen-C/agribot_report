"""Export motion windows from admitted visual-teacher episodes without duplicating images."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from visual_batch import HORIZON, read, write


def has_motion(actions):
    pose_steps = actions[1:, :6]
    return (np.linalg.norm(pose_steps[:, :3], axis=1).sum() >= .004
            or np.linalg.norm(pose_steps[:, 3:6], axis=1).sum() >= .035
            or np.ptp(actions[:, 6]) >= .001)


def export(batch, output):
    from experiments.apple_vision_rl.continuous_chunk import observation_state
    from experiments.apple_vision_rl.continuous_dataset import read_windows, sha256

    index = read(batch / "index.json")
    records, states, actions = [], [], []
    episodes, grippers = Counter(), {}
    for item in index["attempts"]:
        if item["status"] != "accepted":
            continue
        archive = batch / Path(item["archive"]).name
        if any(sha256(archive / name) != digest for name, digest in item["hashes"].items()):
            raise ValueError(f"Episode evidence changed in {archive}")
        windows, stats = read_windows(archive / item["raw"], HORIZON)
        if stats != item["stats"]:
            raise ValueError(f"Window counts changed in {archive}")
        for window in windows:
            if not has_motion(window.actions):
                continue
            records.append(dict(episode=archive.name, site=item["site"], tree=item["tree"],
                                time_ns=window.stamp_ns, instruction=item["instruction"],
                                images=[str(path.relative_to(batch)) for path in window.tracks]))
            states.append(observation_state(window.measured))
            actions.append(window.actions)
            episodes[archive.name] += 1
        if archive.name in episodes:
            grippers[archive.name] = item.get("gripper", {"tool": "lite6_stock"})
    if not records:
        raise ValueError("No verified motion windows are available yet")
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError("Use an unused export path for this dataset snapshot")
    state_array, action_array = np.stack(states), np.stack(actions)
    with output.with_suffix(".npz").open("xb") as stream:
        np.savez_compressed(stream, state=state_array, actions=action_array)
    write(output, dict(batch=str(batch), action_array=output.with_suffix(".npz").name,
                       state_shape=list(state_array.shape), action_shape=list(action_array.shape),
                       image_order=["wrist_rgb", "right_overview_rgb"], examples=records,
                       episodes=dict(episodes), episode_grippers=grippers,
                       training_trees=len({row["tree"] for row in records})))
    print(json.dumps(dict(episodes=len(episodes), windows=len(records)), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("Use a .json manifest path")
    sys.path.insert(0, str(args.report))
    export(args.batch.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
