import json

import numpy as np
import pytest

from experiments.apple_vision_rl import continuous_joint_observation as state
from experiments.apple_vision_rl import continuous_joint_policy_wire as wire
from experiments.apple_vision_rl.continuous_chunk import ACTION_DIM, HORIZON, observation_state
from experiments.apple_vision_rl.continuous_dataset import Window
from experiments.apple_vision_rl.continuous_policy_wire import window
from experiments.apple_vision_rl.paper.compare_measured_joint_trials import last_candidate
from experiments.apple_vision_rl.paper.continuous_joint_live import ObservedPacket


TICK = 1_000_000_000
JOINT_STAMP = 970_000_000
CAMERAS = (960_000_000, 970_000_000)
MEASURED = np.array([.1, -.25, -.5, .75, -1., .4, .008, .007])
POSE = np.array([.2, .1, .3, 0., 0., 0., 1., .015])
LAYOUT = state.JointLayout((-2.,) * 6, (2.,) * 6)


def test_only_the_measured_arm_channels_change_between_ablation_inputs():
    packet = state.pack(POSE, MEASURED[:6])
    control = state.encoded(packet, LAYOUT, state.TCP_ONLY)
    measured = state.encoded(packet, LAYOUT, state.TCP_AND_JOINTS)
    assert control.shape == (7,) and measured.shape == (13,)
    np.testing.assert_array_equal(measured[:7], control)
    np.testing.assert_array_equal(control, observation_state(POSE))
    np.testing.assert_allclose(measured[7:], MEASURED[:6] / 2.)
    assert state.JointLayout.from_document(LAYOUT.document()) == LAYOUT
    with pytest.raises(ValueError, match="ordered|ordering"):
        state.JointLayout.from_document(LAYOUT.document() | {"names": LAYOUT.document()["names"][::-1]})
    with pytest.raises(ValueError, match="angles in radians"):
        LAYOUT.normalize([2.0001, 0., 0., 0., 0., 0.])


@pytest.mark.parametrize("edits,problem", [
    ({}, None),
    ({"feedback_ns": TICK + 1}, "causal matched join"),
    ({"overview_ns": 900_000_000}, "causal matched join"),
    ({"wrist": "previous_wrist.jpg"}, "causal matched join"),
    ({"measured_joints": None}, "complete joint observation"),
    ({"measured_joints": [0.] * 8}, "complete joint observation"),
])
def test_recordings_join_actual_angles_to_the_exact_preexisting_window(tmp_path, edits, problem):
    names = ("1000000000_wrist.jpg", "1000000000_overview.jpg")
    paths = tuple(tmp_path / name for name in names)
    take = Window(paths, TICK, POSE, np.zeros((HORIZON, ACTION_DIM)))
    row = dict(t_ns=TICK, feedback_ns=JOINT_STAMP, wrist=names[0], overview=names[1],
               wrist_ns=CAMERAS[0], overview_ns=CAMERAS[1], measured=POSE.tolist(),
               measured_joints=MEASURED.tolist(), command_joints=[1.] * 8)
    (tmp_path / "samples.jsonl").write_text(json.dumps(row | edits) + "\n")
    if problem:
        with pytest.raises(ValueError, match=problem):
            state.recorded_state(take)
    else:
        np.testing.assert_array_equal(state.recorded_state(take)[8:], MEASURED[:6])


def test_live_packet_keeps_source_stamps_and_cannot_be_reused_with_newer_images():
    views = np.zeros((2, 3, 256, 256), dtype=np.uint8)
    sample = ObservedPacket((TICK, JOINT_STAMP, CAMERAS, MEASURED, POSE, views))
    assert sample.evidence()["feedback_ns"] == JOINT_STAMP

    def predict(images, raw, prompt):
        assert images is views and prompt == "pick"
        np.testing.assert_array_equal(raw[8:], MEASURED[:6])
        return np.zeros((HORIZON, ACTION_DIM))

    assert sample.infer(views, POSE, "pick", predict).shape == (16, 7)
    with pytest.raises(RuntimeError, match="different camera images"):
        sample.infer(views.copy(), POSE, "pick", predict)
    assert sample.evidence()["wire_requests"] == 1
    with pytest.raises(ValueError, match="Old, future or mismatched"):
        ObservedPacket((TICK, TICK + 1, CAMERAS, MEASURED, POSE, views))


def test_local_worker_round_trip_does_not_pass_target_coordinates_or_change_action_contract():
    images = np.full((2, 3, 256, 256), 64, dtype=np.uint8)
    packet = state.pack(POSE, MEASURED[:6])
    doc = wire.encode(images, packet, "pick this apple")
    decoded_images, decoded_packet, prompt = wire.decode(doc)
    np.testing.assert_array_equal(decoded_images, images)
    np.testing.assert_array_equal(decoded_packet, packet)
    assert prompt == "pick this apple"
    with pytest.raises(ValueError, match="Only sensor"):
        wire.decode(doc | {"fruit_position": [.1, .2, .3]})
    assert wire.ready("digest", LAYOUT, state.TCP_AND_JOINTS)["horizon"] == 16
    assert window({"actions": np.zeros((16, 7)).tolist()}).shape == (16, 7)


def test_comparison_matches_the_final_decision_to_the_original_feedback_archive(tmp_path):
    np.savez(tmp_path / "chunk_0000.npz", sampled_ns=TICK, joint_ns=JOINT_STAMP,
             camera_ns=CAMERAS, measured=POSE, joints=MEASURED)
    packet = ObservedPacket((TICK, JOINT_STAMP, CAMERAS, MEASURED, POSE, None))
    decision = dict(selected=None, joint_observation=packet.evidence(), kinematic=[],
                    collision=[dict(rejected="Native collision scene")])
    path = tmp_path / "chunk_0000_candidates.json"
    path.write_text(json.dumps(decision))
    final, _ = last_candidate(tmp_path, LAYOUT)
    assert final["nearest_joint"] == "manipulator_joint5"
    assert final["nearest_margin_rad"] == pytest.approx(1.)
    assert final["collision_denials"] == {"Native collision scene": 1}
    decision["joint_observation"]["feedback_ns"] += 1
    path.write_text(json.dumps(decision))
    with pytest.raises(ValueError, match="does not match its raw"):
        last_candidate(tmp_path, LAYOUT)
