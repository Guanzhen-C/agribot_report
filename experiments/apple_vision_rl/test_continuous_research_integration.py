from types import SimpleNamespace

import numpy as np
import pytest

from .continuous_policy_wire import decode, encode, window
from .paper.continuous_bounded_jaw import bound_jaw
from .paper.continuous_orchard_live import stable_tray
from .paper.continuous_receding_check import longest_prefix, still_feedback
from .paper.full_orchard_retimed_final import correction_allowed
from .retimed_continuous_study import pre_detach_windows


def test_only_sensor_and_language_payload_enters_continuous_worker():
    views = np.arange(2*3*256*256, dtype=np.uint8).reshape(2,3,256,256)
    measured = np.array([.15, .23, .57, 0., 0., 0., 1., .01])
    msg = encode(views, measured, "Pick a reachable apple.")
    observed, pose, prompt = decode(msg)
    assert np.array_equal(views, observed) and np.array_equal(measured, pose)
    assert prompt == "Pick a reachable apple."
    for key in ("fruit_id", "target_xyz", "stage"):
        with pytest.raises(ValueError, match="No fruit pose"):
            decode(msg | {key: "bad"})


def test_native_continuous_actor_output_cannot_be_a_discrete_phase():
    assert window({"actions": [[0.]*7]*16}).shape == (16, 7)
    with pytest.raises(ValueError, match="16 by 7"):
        window({"actions": [1, 7]})
    with pytest.raises(ValueError, match="16 by 7"):
        window({"actions": [[float('nan')]*7]*16})


def test_jaw_saturation_preserves_all_six_learned_pose_components():
    raw = np.full((16,7), .03)
    raw[0,6] = -.001
    raw[1,6] = .008
    limited = bound_jaw(raw)
    assert np.array_equal(limited[:,:6], raw[:,:6])
    assert limited[0,6] == 0 and limited[1,6] == .008 and limited[2,6] == .0178
    assert raw[2,6] == .03


def test_new_slow_labels_never_cross_the_legacy_fixture_transfer():
    ns = 1_000_000_000
    phases = [(2*ns, "ADVANCE"), (4*ns, "CLOSE"), (6*ns, "DETACH")]
    rows = [SimpleNamespace(stamp_ns=round(t*ns)) for t in (1.8, 2., 4., 4.3, 4.4, 4.5, 6.1)]
    retained = pre_detach_windows(rows, phases, 16)
    assert retained == rows[1:4]
    with pytest.raises(ValueError, match="out of order"):
        pre_detach_windows(rows, [(3*ns, "ADVANCE"), (2*ns, "CLOSE"), (6*ns, "DETACH")], 16)


def test_final_correction_honors_actual_endpoint_and_original_footprint():
    free = SimpleNamespace(covers_footprint=lambda pose, hull: True)
    blocked = SimpleNamespace(covers_footprint=lambda pose, hull: False)
    observed = lambda d: dict(base_in_world=[8.+d, 2., .05, 0., 0., 0., 1.])
    assert not correction_allowed(observed(.18), [8.,2.,3.14], .263, (free,free), [])
    assert correction_allowed(observed(.32), [8.,2.,3.14], .263, (free,free), [])
    with pytest.raises(RuntimeError, match="reapproach"):
        correction_allowed(observed(.32), [8.,2.,3.14], .263, (free,blocked), [])
    with pytest.raises(RuntimeError, match="reapproach"):
        correction_allowed(observed(.60), [8.,2.,3.14], .263, (free,free), [])


def test_deposit_requires_repeated_stable_physical_tray_positions():
    positions = [{"center_in_base": [-.05, -.02, .245+i*.001]} for i in range(5)]
    assert not stable_tray(positions[:-1])
    assert stable_tray(positions)
    assert not stable_tray(positions[:-1]+[{"center_in_base": [-.05,-.02,.28]}])


def test_receding_action_can_only_commit_a_certified_initial_prefix():
    tried = []

    def check(count):
        tried.append(count)
        if count > 2:
            raise ValueError("joint speed")
        return count

    assert longest_prefix(check) == 2
    assert tried == [4,3,2]


def test_reobservation_requires_a_fresh_stationary_sensor_history():
    history = [(k, [0.,0.,0.,0.,0.,0.,.008,.008]) for k in range(100_000_000,231_000_000,25_000_000)]
    assert still_feedback(history, 240_000_000) == 225_000_000
    assert still_feedback(history, 300_000_000) is None
    history[-1][1][3] = .01
    assert still_feedback(history, 240_000_000) is None
