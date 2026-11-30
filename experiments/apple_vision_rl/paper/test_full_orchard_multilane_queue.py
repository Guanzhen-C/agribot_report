"""Historical support has to be one real pose with the right heading."""

import math

import pytest

from .full_orchard_multilane_queue import DriveLane, validate_reference, witness


def row(x, y=0., yaw=0., t=1., permitted=True):
    return dict(pose=[x,y,0.,0.,0.,math.sin(yaw/2),math.cos(yaw/2)],sim_time_sec=t,permitted=permitted)


def test_pose_witness_is_not_hidden_by_more_than_32_closer_reverse_samples():
    old = DriveLane.build("older",[row(0., .08, math.pi, t) for t in range(50)] + [row(.2, t=51.)])
    fresh = DriveLane.build("newer",[row(.4),row(.01, permitted=False)])
    match = witness([old,fresh],[0.,0.,0.],.35)
    assert (match["run"],match["line"],match["sim_time_sec"]) == ("older",51,51.)
    assert match["gap_m"] == pytest.approx(.2)
    assert witness([fresh], [0.,0.,0.], .35) is None


def test_no_mixing_of_pose_and_heading_or_relaxed_radius():
    lane = DriveLane.build("route",[row(.10, yaw=.22),row(.36),row(.3, yaw=math.pi)])
    assert witness([lane],[0.,0.,0.],.35) is None
    assert witness([lane],[0.,0.,-math.pi],.35)["heading_error_rad"] == pytest.approx(0.)
    with pytest.raises(ValueError,match="admission radius"):
        witness([lane],[0.,0.,0.],.40)


def test_audited_reference_must_include_original_map_spawn_and_full_route(tmp_path):
    route = dict(waypoints=[[float(i),0.,0.] for i in range(1,24)],pose=[0.,0.,0.],map=str(tmp_path/"original.yaml"))
    plan = dict(fixed_waypoints=route["waypoints"],start=route["pose"],full_map=route["map"])
    complete = dict(full_route=True)
    trace = [row(float(i),t=float(i)) for i in range(1,24)]
    validate_reference(plan,complete,route,trace)
    for other, proof, rows in [(plan,dict(full_route=False),trace),
                                (plan|dict(full_map=str(tmp_path/"cropped.yaml")),complete,trace),
                                (plan|dict(start=[1.,0.,0.]),complete,trace),
                                (plan,complete,trace[:-1])]:
        with pytest.raises(ValueError,match="same original twenty-three"):
            validate_reference(other,proof,route,rows)
