from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .full_orchard_retimed_campaign import check_dwell
from .full_orchard_retimed_capture import JawHold, latest_bilateral


MODEL = "harvest_apple_8"


def contact(side, model=MODEL):
    return (f"{model}::fruit::grasp_stem", f"hil_ackermann::manipulator_finger{side}::stem_soft_pad_collision")


def test_opposite_sensor_frames_must_be_fresh_and_on_the_same_stem():
    frames = {1: (9.94, [contact(1)]), 2: (9.96, [contact(2)])}
    assert latest_bilateral(frames, MODEL, 10., 9.90) == [(9.94, contact(1)), (9.96, contact(2))]
    assert latest_bilateral(frames, MODEL, 10.05, 9.90) is None
    assert latest_bilateral(frames, MODEL, 10., 9.95) is None
    assert latest_bilateral(frames | {2: (9.98, [])}, MODEL, 10., 9.90) is None
    assert latest_bilateral(frames | {2: (9.99, [contact(2, "harvest_apple_9")])}, MODEL, 10., 9.90) is None
    assert latest_bilateral(frames | {2: (9.99, [contact(1)])}, MODEL, 10., 9.90) is None


def test_hold_requires_time_and_resets_after_contact_loss_or_joint_drift():
    hold = JawHold()
    wrist = np.array([.5, .1, .7])
    hold_start = 3.
    rot = Rotation.identity()
    for i in range(9):
        assert not hold.add(hold_start + i*.05, 100.+i*.05, wrist, rot, .004, True)
    assert not hold.add(3.45, 100.45, wrist, rot, .004, False)
    assert not hold.rows
    for i in range(11):
        done = hold.add(4.+i*.05, 101.+i*.05, wrist+np.array([.0001*i, 0., 0.]), rot, .004, True)
    assert done
    assert not hold.add(4.55, 101.55, wrist+np.array([.003, 0., 0.]), rot, .004, True)
    assert not hold.rows
    assert not hold.add(4.60, 101.60, wrist, rot, .004, True)
    assert not hold.add(4.65, 101.60, wrist, rot, .004, True)
    assert not hold.rows


def witness():
    rows = []
    for i in range(11):
        stamp = 15.+i*.05
        rows.append(dict(sim_s=stamp, joint_receipt=25.+i*.05, measured_gap_m=.004,
                         measured_tcp_m=[.5+.0001*i, .1, .7], measured_tcp_xyzw=[0., 0., 0., 1.],
                         pad_pairs=[(stamp-.025, contact(1)), (stamp-.04, contact(2))],
                         contact_interruptions=7, translation_m=0., angle_rad=0.))
    return dict(model=MODEL, rows=rows)


@pytest.mark.parametrize("field,value,reason", [
    ("measured_tcp_m", [.503, .1, .7], "exceeded"),
    ("measured_tcp_xyzw", Rotation.from_rotvec([0., 0., .05]).as_quat().tolist(), "exceeded"),
    ("measured_tcp_xyzw", [0., 0., 0., 2.], "unit quaternions"),
    ("measured_gap_m", .019, "unstable"),
    ("joint_receipt", 25., "Nonfresh"),
    ("contact_interruptions", 8, "interruption"),
    ("pad_pairs", [(15., contact(1)), (15.48, contact(2))], "stale"),
    ("pad_pairs", [(15.48, contact(1)), (15.48, contact(2, "harvest_apple_9"))], "same original"),
])
def test_independent_hold_reaudits_measured_pose_and_pad_frames(field, value, reason):
    proof = witness()
    check_dwell(proof)
    corrupted = deepcopy(proof)
    corrupted["rows"][-1][field] = value
    with pytest.raises(ValueError, match=reason):
        check_dwell(corrupted)
