"""Train vision-only PPO over replayed wrist frames and measured contact labels."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import torch

from policy import WristEncoder
from task import COMMIT, IMAGE_SIZE, MAX_ACTIONS, STAGE_ACTIONS, depth_observation, depth_rule


@dataclass(frozen=True)
class WristCapture:
    name: str
    images: np.ndarray
    offsets: np.ndarray
    contact: np.ndarray

    @classmethod
    def read(cls, path, depth=False):
        with np.load(path, allow_pickle=False) as data:
            images, offsets, contact = (data[n] for n in ("images", "offsets", "bilateral"))
            depth_m = data["depth_m"] if depth else None
        n = len(offsets)
        if images.shape != (n, 3, IMAGE_SIZE[1], IMAGE_SIZE[0]) or images.dtype != np.uint8:
            raise ValueError(f"Incompatible wrist frames in {path}")
        if contact.shape != (n,) or contact.dtype != np.bool_ or n < 3 or not np.all(np.diff(offsets) == 2):
            raise ValueError(f"Invalid contact labels or alignment grid in {path}")
        if not np.any(contact) or np.all(contact):
            raise ValueError(f"Need both successful and unsuccessful simulated closes: {path}")
        if depth:
            if depth_m.shape != (n, 480, 640):
                raise ValueError(f"Incompatible wrist depth images in {path}")
            images = np.stack([depth_observation(frame) for frame in depth_m])
        return cls(path.parent.name, images, offsets, contact)


class ReplayWrist(gym.Env):
    def __init__(self, captures):
        super().__init__()
        self.captures = captures
        if captures[0].images.ndim == 2:
            self.observation_space = gym.spaces.Box(np.array([-2., 0., 0.], dtype=np.float32),
                                                    np.array([2., 1., 1.], dtype=np.float32))
        else:
            self.observation_space = gym.spaces.Box(0, 255, shape=captures[0].images.shape[1:], dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        case = (options or {}).get("case", int(self.np_random.integers(len(self.captures))))
        self.capture = self.captures[case]
        self.index = (options or {}).get("index", int(self.np_random.integers(len(self.capture.offsets))))
        self.steps = 0
        return self.capture.images[self.index], {}

    def step(self, action):
        self.steps += 1
        action = int(action)
        close = action == COMMIT
        if close:
            success = bool(self.capture.contact[self.index])
            reward = 2.0 if success else -1.0
        else:
            before = self.index
            self.index = int(np.clip(before + STAGE_ACTIONS[action], 0, len(self.capture.offsets)-1))
            positive = np.flatnonzero(self.capture.contact)
            progress = min(abs(positive-before)) - min(abs(positive-self.index))
            reward = .12 * progress - (.08 if before == self.index else .025)
            success = False
        return (self.capture.images[self.index], float(reward), close,
                self.steps >= MAX_ACTIONS and not close, {"bilateral": success})


def evaluate(predict, captures):
    env = ReplayWrist(captures)
    results = []
    for case, data in enumerate(captures):
        for start in range(len(data.offsets)):
            image, _ = env.reset(options={"case": case, "index": start})
            actions, ended = [], False
            while not ended:
                action = int(predict(image))
                image, _, terminated, truncated, info = env.step(action)
                actions.append(action)
                ended = terminated or truncated
            results.append(dict(capture=data.name, start_mm=int(data.offsets[start]), actions=actions,
                                direct_close=bool(data.contact[start]), bilateral=info["bilateral"]))
    return dict(total=len(results), direct_close=sum(item["direct_close"] for item in results),
                policy=sum(item["bilateral"] for item in results), episodes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--depth", action="store_true", help="Use geometric cues extracted from wrist depth")
    args = parser.parse_args()
    training = [WristCapture.read(path, args.depth) for path in args.data]
    holdout = [WristCapture.read(path, args.depth) for path in args.holdout]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    env = ReplayWrist(training)
    check_env(env)
    model = PPO("MlpPolicy" if args.depth else "CnnPolicy", env, seed=args.seed, device="cpu",
                learning_rate=0.001 if args.depth else 0.0005,
                n_steps=128, batch_size=64, n_epochs=6, gamma=.93, ent_coef=.01,
                policy_kwargs=(dict(net_arch=[32, 32]) if args.depth else
                               dict(features_extractor_class=WristEncoder, net_arch=[32])), verbose=1)
    model.learn(total_timesteps=args.steps, log_interval=8)
    model.save(args.output / "wrist_ppo.zip")
    def predict(image):
        return model.predict(image, deterministic=True)[0]

    report = dict(scope="Replay of Gazebo wrist images and bilateral-contact samples, no detachment",
                  observation="depth_geometry" if args.depth else "rgb_cnn",
                  updates=int(model.num_timesteps), seed=args.seed, replay=evaluate(predict, training))
    if holdout:
        report["holdout"] = evaluate(predict, holdout)
    if args.depth:
        for name, cases in [("replay", training), ("holdout", holdout)]:
            if cases:
                report[name]["depth_rule"] = evaluate(depth_rule, cases)["policy"]
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: {n: v for n, v in report[k].items() if n != "episodes"}
                      for k in ("replay", "holdout") if k in report}), flush=True)


if __name__ == "__main__":
    main()
