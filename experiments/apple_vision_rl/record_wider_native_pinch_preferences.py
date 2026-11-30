"""Enroll the complete signed approach band and reserve two new calibration trees."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import record_sampled_pinch_preferences as base
from .paper.approach_capture import fingerprints


NEW_CALIBRATION = frozenset((48, 329))


def bank(a):
    course = base.course.pinch
    signed, trees, pins, get = course.enroll(a)
    earlier, ready = course.GROUPS
    opened = {t: signed[earlier][t] for t in trees}
    closed = {t: signed[ready][t] for t in trees}
    if len(opened) < 10 or sum(map(len, opened.values())) < 185:
        raise ValueError("Wider candidate training needs the original long approach and wrist correction band")
    return opened, closed, pins | fingerprints([Path(__file__)]), get


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("axis", "data", "labels", "urdf", "fit", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--visited", type=lambda s: Path(s).resolve(), action="append", required=True)
    p.add_argument("--per-phase", type=int, default=10)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if not 7 <= a.per_phase <= 12:
        p.error("Ensure adequate longitudinal coverage per independent tree")
    torch.set_num_threads(2)
    with patch.object(base.course, "bank", bank), patch.object(base, "CALIBRATION_TREES", NEW_CALIBRATION):
        base.run(a)
