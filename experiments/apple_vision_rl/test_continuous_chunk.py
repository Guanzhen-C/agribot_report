import json

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from experiments.apple_vision_rl.continuous_chunk import (
    ACTION_DIM, EXECUTE_STEPS, HORIZON, MAX_GAP_M, MAX_OBSERVATION_AGE_NS, PERIOD_NS, camera_pair,
    causal_sample, denormalize_actions, integrate, normalize_actions, observation_state, prefix_targets,
    relative_actions,
)
from experiments.apple_vision_rl.continuous_dataset import images_for, read_windows
from experiments.apple_vision_rl.continuous_execution import compile_prefix
from experiments.apple_vision_rl.continuous_teacher_timing import retime


def pose(x=0., rotation=None, opening=MAX_GAP_M):
    r = Rotation.identity() if rotation is None else rotation
    return np.array([x, .04, .24, *r.as_quat(), opening])


def test_relative_rotations_use_base_axes_and_ignore_quaternion_sign():
    anchor = pose(rotation=Rotation.from_euler("z", 3.12))
    a = np.array([[.005, 0., 0., .13, .04, -.01, .01],
                  [.006, .002, 0., .01, .05, .02, .007]])
    goals = integrate(anchor, a)
    goals[0, 3:7] *= -1.
    np.testing.assert_allclose(relative_actions(anchor, goals), a, atol=1.e-14)
    predicted_orientation = Rotation.from_rotvec(a[1, 3:6]) * Rotation.from_rotvec(a[0, 3:6])
    predicted_orientation *= Rotation.from_quat(anchor[3:7])
    np.testing.assert_allclose(Rotation.from_quat(goals[-1, 3:7]).as_matrix(), predicted_orientation.as_matrix())


def test_state_and_seven_axis_action_normalization_are_distinct():
    q = pose(rotation=Rotation.from_euler("z", np.pi / 2.))
    s = observation_state(q)
    assert s.dtype == np.float32
    np.testing.assert_allclose(s, [0., .04, .24, 0., 0., .5, 1.])
    a = np.array([.010, 0., 0., 0., .17, .02, .006])
    np.testing.assert_allclose(denormalize_actions(normalize_actions(a)), a, atol=1.e-8)


def test_receding_horizon_rejects_stale_or_unsafe_prefixes():
    a = np.zeros((HORIZON, ACTION_DIM))
    a[:, 0] = .008
    a[:, 6] = .009
    a[-1, 3] = -.7  # Outside the committed prefix and never sent to the robot.
    result = prefix_targets(pose(), a, 123, 124)
    assert result.shape == (EXECUTE_STEPS, 8)
    assert result[-1, 0] == pytest.approx(.008 * EXECUTE_STEPS)
    with pytest.raises(ValueError, match="Stale"):
        prefix_targets(pose(), a, 123, 124 + MAX_OBSERVATION_AGE_NS)
    with pytest.raises(ValueError, match="Stale"):
        prefix_targets(pose(), a, 123, 122)
    a[0, 0] = .06
    with pytest.raises(ValueError, match="bounds"):
        prefix_targets(pose(), a, 123, 124)


def test_causal_pair_ignores_future_and_late_reordered_messages():
    ms = 10**6
    queue = [(990*ms, "latest"), (1010*ms, "future"), (980*ms, "reordered")]
    assert causal_sample(queue, 1000*ms, 80*ms) == queue[0]
    assert camera_pair(1000*ms, queue, [(930*ms, "old")]) is None
    assert camera_pair(1000*ms, queue, [(944*ms, "other")]) == [queue[0], (944*ms, "other")]


def fixture(tmp_path, *, remove_control_at=None, move=.005, future_image=False):
    rows = []
    for i in range(HORIZON + 1):
        if i == remove_control_at:
            continue
        stamp = PERIOD_NS * (10 + i)
        row = dict(t_ns=stamp, feedback_ns=stamp, command_ns=stamp,
                   target=pose(i*move).tolist(), measured=pose(i*move).tolist())
        if i == 0:
            row.update(wrist=f"{stamp}_wrist.jpg", overview=f"{stamp}_overview.jpg", wrist_ns=stamp,
                       overview_ns=stamp + (1 if future_image else 0))
            for k in ("wrist", "overview"):
                Image.new("RGB", (320, 240), (192, 10, 2)).save(tmp_path / row[k])
        rows.append(row)
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_action_windows_only_need_camera_images_at_the_observed_anchor(tmp_path):
    fixture(tmp_path)
    windows, stats = read_windows(tmp_path, HORIZON)
    assert len(windows) == stats["usable"] == 1
    assert stats["with_images"] == 1
    assert images_for(windows[0]).shape == (2, 3, 256, 256)
    assert windows[0].actions.shape == (HORIZON, ACTION_DIM)
    np.testing.assert_allclose(windows[0].actions[:, 0], np.full(HORIZON, .005))


def test_action_windows_never_fill_missing_control(tmp_path):
    fixture(tmp_path, remove_control_at=6)
    windows, stats = read_windows(tmp_path, HORIZON)
    assert not windows and stats["broken"] == 1


def test_unsafe_trajectories_are_not_clipped_into_expert_targets(tmp_path):
    fixture(tmp_path, move=.065)
    windows, stats = read_windows(tmp_path, HORIZON)
    assert not windows and stats["out_of_bounds"] == 1


def test_action_windows_reject_camera_frames_from_the_future(tmp_path):
    fixture(tmp_path, future_image=True)
    with pytest.raises(ValueError, match="synchronized"):
        read_windows(tmp_path, HORIZON)


def lifted_chunk(gap=MAX_GAP_M):
    a = np.zeros((HORIZON, ACTION_DIM))
    a[:, 0], a[:, 6] = .005, gap
    s = np.r_[np.zeros(6), MAX_GAP_M / 2., MAX_GAP_M / 2.]
    return a, s, np.r_[[-3.] * 6, 0., 0.], np.r_[[3.] * 6, MAX_GAP_M / 2., MAX_GAP_M / 2.]


def test_joint_prefix_only_commits_twenty_50_hz_setpoints():
    a, start, lower, upper = lifted_chunk(.016)
    calls = []

    def check(q):
        calls.append(tuple(q))
        return True

    points, dt = compile_prefix(pose(), a, 1, 2, start, lower, upper, np.full(8, .18),
                                lambda p, _, seed: np.r_[p[0], seed[1:]], check)
    assert points.shape == (21, 8) and len(calls) == 21
    np.testing.assert_allclose(dt[:-1], .02)
    assert dt[-1] == 0. and np.sum(dt) == pytest.approx(.4)
    np.testing.assert_allclose(points[-1, [0, 6, 7]], [.02, .008, .008])


def test_joint_prefix_rejects_a_branch_jump_or_collision_between_endpoints():
    a, start, lower, upper = lifted_chunk()
    with pytest.raises(ValueError, match="joint speed"):
        compile_prefix(pose(), a, 1, 2, start, lower, upper, np.full(8, .4),
                       lambda _p, _r, _seed: np.full(6, .5), lambda _q: True)
    with pytest.raises(ValueError, match="Interpolated"):
        compile_prefix(pose(), a, 1, 2, start, lower, upper, np.full(8, .4),
                       lambda p, _, seed: np.r_[p[0], seed[1:]], lambda q: not .0015 < q[0] < .0025)


def test_teacher_timing_keeps_geometry_and_retains_20ms_command_spacing():
    def sample(_trajectory, period):
        t = np.r_[np.arange(0., .53, period), .53]
        # Keep a curved configuration path, not a straight interpolation of endpoints.
        return np.column_stack([.4*t, .1*t**2, .9*t, t*0., t*0., t*0.]), np.r_[np.diff(t), 0.], .53

    def fk(q):
        return q[:3] * [1., 1., 0.], Rotation.from_rotvec([0., 0., q[2]])

    joints, dt, seconds, report = retime(None, sample, fk)
    assert report["scale"] > 3. and report["linear_m_s"] <= .12 and report["angular_rad_s"] <= .8
    assert seconds == pytest.approx(dt.sum()) and dt[:-1].max() <= .02000001
    np.testing.assert_allclose(joints[:, 1], .1*(joints[:, 0]/.4)**2)
    np.testing.assert_allclose(joints[-1], sample(None, .02)[0][-1])
