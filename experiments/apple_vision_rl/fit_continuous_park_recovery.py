"""Balance both real corrective directions while adding complete parked supervision."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import fit_continuous_custody_mix as custody
from .continuous_dataset import sha256


# Exactly half of the second slot is physical custody. Partial clips replace one
# opportunity from each recovery direction, rather than only the ascent direction.
BLOCK = ("descent_onset", "custody", "ascent_onset", "custody",
         "descent_motion", "custody", "partial", "custody",
         "descent_onset", "custody", "ascent_onset", "custody",
         "partial", "custody", "ascent_motion", "custody")
SEED = 36517


def training_batches(route, corrections, native, partial, steps):
    rngs = {name: np.random.default_rng(SEED+i) for i, name in enumerate(dict.fromkeys(BLOCK))}
    cases = {name: [r for r in corrections if r["region"] == name] for name in custody.recover.REGIONS}
    if not all(cases.values()):
        raise ValueError("Both correction directions need independently measured examples")
    held_stages = sorted(partial)
    physical_index = partial_index = 0
    for i, example in enumerate(custody.contact.batches(route, steps)):
        kind = BLOCK[i % len(BLOCK)]
        rng = rngs[kind]
        if kind == "custody":
            stage = custody.SCHEDULE[physical_index % len(custody.SCHEDULE)]
            example[1] = custody.one(native, stage, rng)
            physical_index += 1
        elif kind == "partial":
            example[1] = custody.one(partial, held_stages[partial_index % len(held_stages)], rng)
            partial_index += 1
        else:
            direction, segment = kind.split("_")
            options = cases[direction]
            candidate = options[int(rng.integers(len(options)))]
            windows = candidate["early" if segment == "onset" else "moving"]
            example[1] = windows[int(rng.integers(len(windows)))], custody.launch.PROMPT
        yield example


def fit(args):
    original = custody.write
    source = Path(__file__).resolve()

    def write(path, data):
        if path.name in ("protocol.json", "comparison.json") and "inputs" in data:
            data = data | dict(inputs=data["inputs"] | {str(source): sha256(source)},
                               second_slot_schedule=BLOCK, curriculum_seed=SEED,
                               correction_onset_per_direction_per_block=2)
        return original(path, data)

    with patch.object(custody, "training_batches", training_batches), patch.object(custody, "write", write):
        return custody.fit(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    as_path = lambda s: Path(s).resolve()
    for field in ("manifest", "initial", "slow-route", "action-reference", "recovery", "recovery-fit",
                  "control", "phases", "output"):
        parser.add_argument("--"+field, type=as_path, required=True)
    parser.add_argument("--hold", type=as_path, action="append", nargs=2, required=True)
    for field in ("admit", "physical-train", "physical-test"):
        parser.add_argument("--"+field, type=as_path, action="append", required=True)
    parser.add_argument("--recovery-hold", nargs=2, required=True)
    parser.add_argument("--steps", type=int, choices=range(80, 361), default=240, metavar="80..360")
    parser.add_argument("--min-trees", type=int, choices=range(4, 21), default=4, metavar="4..20")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    torch.set_num_threads(2)
    fit(parser.parse_args())
