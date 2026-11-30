import copy

import numpy as np
import pytest

from . import full_orchard_axial_capture as axial


def stages(last):
    return [dict(base_index=i, labels=[1, 1, 1, value]) for i, value in enumerate([1, 1, last])]


def test_depth_selected_only_with_all_phases_and_one_common_angle():
    proof = lambda depth, angle, result: dict(depth_m=depth, angle=angle, stages=stages(result), passed=True)
    entries = [proof(.016, (.2, -.3), 0), proof(.020, (.1, -.2), 1), proof(.039, (0., -.2), 1),
               proof(.012, (-.72, -.34), 1), proof(.012, (-.72, -.34), 1), proof(.012, (-.60, -.34), 1)]
    assert axial.eligible_choices(entries, .04) == dict(depth_m=.012, stem_m=.04,
                                                         angles=[(-.72, -.34), (-.60, -.34)], repetitions=3)


def test_observer_candidates_change_only_chosen_grasp_and_not_inputs():
    frames = dict(fruits=[dict(model="a", grasp_in_base=[.4, .5, .6], stem_axis_in_base=[0., 0., 1.],
                               socket_to_branch_m=.04, socket_in_world=[1, 2, 3]), dict(model="b")])
    intact = copy.deepcopy(frames)
    corrected = axial.adjusted_observation(frames, "a", dict(depth_m=.012, stem_m=.04))
    assert frames == intact and corrected["fruits"][1] == intact["fruits"][1]
    assert corrected["fruits"][0]["socket_in_world"] == intact["fruits"][0]["socket_in_world"]
    assert np.allclose(corrected["fruits"][0]["grasp_in_base"], [.4, .5, .592])
    with pytest.raises(RuntimeError, match="does not match"):
        axial.adjusted_observation(frames, "a", dict(depth_m=.012, stem_m=.07))
    with pytest.raises(RuntimeError, match="exactly once"):
        axial.adjusted_observation(frames, "b2", dict(depth_m=.012, stem_m=.04))


def test_plan_must_bind_same_orchard_and_exact_original_station():
    book = dict(schema=axial.DEPTH_SCHEMA, fixed_waypoints=[[1.], [2.]], source="fixed",
                side=0, ready={"a":dict(park=dict(pose=[1., 2., .1], arc_m=33.), depth_m=.012, stem_m=.04)})
    route = dict(source="fixed", fixed_waypoints=[[1.], [2.]],
                 legs=[dict(harvest=dict(pose=[1., 2., .1], arc_m=33., sites=["a"]))])
    assert axial.checked_depths(route, book, 0) == book["ready"]
    wrong = copy.deepcopy(route)
    wrong["legs"][0]["harvest"]["arc_m"] += .01
    assert axial.checked_depths(wrong, book, 0) == {}
    with pytest.raises(ValueError, match="arrival side"):
        axial.checked_depths(route, book, 1)
