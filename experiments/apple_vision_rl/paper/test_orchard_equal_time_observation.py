from copy import deepcopy
from unittest.mock import patch

import pytest

from . import orchard_equal_time_observation as study


def test_development_calibration_is_monotone_and_preserves_unavailable_scores():
    rows = [dict(tree=tree, key=f"{tree}:{i}", status="usable", contact=y, initial_probability=p)
            for tree in (7,11,13) for i,(y,p) in enumerate(((True,.68),(False,.38),(True,.72),(False,.35)))]
    model = study.fit_development(rows)
    assert model["trees"] == [7,11,13] and model["n"] == 12
    assert model["after_brier"] < model["before_brier"]
    assert study.apply_calibration(.38,model) < study.apply_calibration(.68,model)
    assert study.apply_calibration(None,model) is None


def frame(t, x=0.):
    return dict(stamp=t,tcp=[x,0.,0.,0.,0.,0.,1.],base=[0.,0.,0.,0.,0.,0.,1.])


@pytest.mark.parametrize("role,motion", [("stationary",0.), ("forward",study.STEP_M)])
def test_position_time_and_native_dispatch_must_all_agree(role, motion):
    start = 2_000_000_000
    near = frame(start,study.SHORT_M)
    later = frame(start+study.DELAY_NS,study.SHORT_M+motion)
    fruit = frame(0)["tcp"]
    far, close = frame(1_000_000_000), frame(5_000_000_000)
    receipt = dict(path="/short.npz")
    raw = dict(role=role,command_ns=6_000_000_000,frames={
        "early":dict(short_middle=dict(observation=receipt,fruit_in_world=fruit)),
        "middle":dict(fruit_in_world=fruit,timing=dict(role=role,measured_ns=study.DELAY_NS,first_ns=start,
                     planned_ns=500_000_000,checked_ns=start+100_000_000,dispatched=role=="forward"))})
    cmd = dict(sim_time_ns=start+300_000_000,joint_names=list(range(6)))
    timeline = [cmd] if role=="forward" else []
    with patch.object(study.SHARED.PAIR.truth,"causal",return_value=near):
        checked, a, b, proof = study.individual_witness(receipt,raw,(far,later,close),timeline)
        assert checked == near and proof["elapsed_ns"] == study.DELAY_NS
        assert a == pytest.approx(study.SHORT_M) and b == pytest.approx(motion)
        with pytest.raises(ValueError,match="command history"):
            study.individual_witness(receipt,raw,(far,later,close),[] if timeline else [cmd])
        if role=="forward":
            reverse = frame(later["stamp"],study.SHORT_M-motion)
            with pytest.raises(ValueError, match="wrong direction"):
                study.individual_witness(receipt,raw,(far,reverse,close),timeline)


def test_cold_pair_requires_matched_pose_time_and_same_physical_label():
    a = dict(status="usable", physical_mm=.55, contact=True,
             witness=dict(first=frame(1),elapsed_ns=study.DELAY_NS,target_pose=frame(0)["tcp"]))
    b = deepcopy(a)
    assert study.pair_checks(a,b)["admitted"]
    assert not study.pair_checks(a,b|dict(contact=False))["admitted"]
    b["witness"]["elapsed_ns"] += study.PAIR_TIME_NS+1
    assert study.pair_checks(a,b)["tests"]["time"] is False
    assert study.pair_checks(a,b|dict(status="closure_unavailable"))["cause"] == "unavailable"
