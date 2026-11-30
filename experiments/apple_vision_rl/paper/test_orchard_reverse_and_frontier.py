"""Check independent direction gating and original-station provenance."""

from types import SimpleNamespace
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ..parked_scene import JOINTS
from .joint_stations import read, save
from .orchard_constrained_custody import MAX_STEP_RAD, sample_native
from .orchard_fixed_station_retry import FIXED_PARKING_LIBRARY, prepare as prepare_fixed_retry
from .orchard_new_station_collection import SCHEMA as FRONTIER_SCHEMA
from .orchard_new_station_collection import NATIVE_ARM, native_station
from .orchard_reverse_receding import capsule_distance
from .orchard_reverse_tracking import split_path
from .orchard_stowed_feedback_retry import startup_failure


def point(x,y,yaw):
    return SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x,y=y),
        orientation=SimpleNamespace(z=math.sin(yaw/2.),w=math.cos(yaw/2.))))


def test_cusp_keeps_both_contiguous_native_paths():
    start, cusp, finish = point(0,0,0),point(2,0,0),point(1,0,0)
    segments = split_path(SimpleNamespace(poses=[start,cusp,point(2,0,0),finish]))
    assert [mode for mode,_ in segments] == [1,-1]
    assert segments[0][1].poses == [start,cusp]
    assert segments[1][1].poses == [cusp,finish]
    with pytest.raises(ValueError,match="in-place"):
        split_path(SimpleNamespace(poses=[start,point(0,0,.4),finish]))


def test_corridor_uses_segment_not_only_vertices():
    assert capsule_distance([.8,.05],[[0,0],[0,0],[2,0]]) == pytest.approx(.05)
    assert capsule_distance([2.12,.16],[[0,0],[2,0]]) == pytest.approx(.20)


def test_native_station_requires_signed_case_chain_identity():
    entry = dict(state="complete_chain_found",angle=[.0,-.2],checked=[dict(angle=[.0,-.2],labels=[1,1,1,1])])
    source = dict(schema=NATIVE_ARM,results=[dict(site="background_5",passing=[entry])])
    assert native_station(source,"background_5",entry)
    assert not native_station(source,"background_6",entry)
    assert not native_station(source,"background_5",entry|dict(angle=[.2,-.2]))


def test_fixed_retry_keeps_only_registered_unresolved_cases(tmp_path):
    source = tmp_path / "previous"
    results = source / "results"
    results.mkdir(parents=True)
    fixture = tmp_path / FIXED_PARKING_LIBRARY
    fixture.touch()
    cases = [dict(key=str(i), site=f"background_{i}", park=[i, 0, 0]) for i in range(3)]
    save(source / "protocol.json", dict(schema=FRONTIER_SCHEMA, inputs={}, tasks=cases))
    save(results / "0.json", dict(case=cases[0], verified="verified_stow_to_tray.json"))
    save(results / "1.json", dict(case=cases[1], verified=None))
    retry = tmp_path / "retry"
    prepare_fixed_retry(source, fixture, retry)
    config = read(retry / "protocol.json")
    assert config["tasks"] == cases[1:]
    assert str(fixture) in config["inputs"]
    assert str(results / "1.json") in config["inputs"]

    save(results / "2.json", dict(case=cases[1], verified=None))
    with pytest.raises(ValueError, match="registered station"):
        prepare_fixed_retry(source, fixture, tmp_path / "invalid_retry")


def test_startup_retry_is_not_admitted_once_motion_was_issued(tmp_path):
    key = "001_background_83"
    trial = tmp_path / "trials" / key
    trial.mkdir(parents=True)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / f"{key}.log").write_text("KeyError: 'manipulator_joint1'\n")
    save(trial / "harvest.json", dict(events=[]))
    assert startup_failure(tmp_path, key)
    (trial / "arm_commands.jsonl").touch()
    assert not startup_failure(tmp_path, key)


def test_loaded_resampling_checks_start_retains_endpoint_and_rejects_winding():
    plant = SimpleNamespace(lower=np.full(6, -5.), upper=np.full(6, 5.),
        pose=lambda q: (q[:3].copy(), Rotation.from_rotvec(q[3:])))
    start = np.zeros(6)
    goal = np.array([.3, .2, 0., .05, 0., 0.])
    native = lambda *states: SimpleNamespace(joint_names=JOINTS,
        points=[SimpleNamespace(positions=q.tolist()) for q in states])
    states, points, rotations = sample_native(plant, native(start, goal), start)
    np.testing.assert_array_equal(states[-1], goal)
    assert np.max(abs(np.diff(states, axis=0))) <= MAX_STEP_RAD
    assert points[-1, 0] == pytest.approx(.3)
    assert rotations[-1].magnitude() == pytest.approx(.05)
    with pytest.raises(RuntimeError, match="measured"):
        sample_native(plant, native(goal), start)
    with pytest.raises(RuntimeError, match="winds"):
        sample_native(plant, native(start, np.ones(6) * 1.7, start), start)
