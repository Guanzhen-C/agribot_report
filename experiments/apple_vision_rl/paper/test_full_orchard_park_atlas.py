import math

import numpy as np
from scipy.spatial.transform import Rotation

from .full_orchard_park_atlas import alternatives, park_key, shortlist, shoulder_positions


def test_shoulder_uses_measured_roll_pitch_and_parking_yaw():
    reference = np.r_[1., 3., .2, Rotation.from_euler("xyz", [.1, -.12, 1.2]).as_quat()]
    positions = np.array([[6., 1.3, 3.4, -.7]])
    pivot = [.2, 0., .38]
    shoulder, gaps = shoulder_positions(positions, reference[None], pivot)
    expected = [1.3, 3.4, .2]+Rotation.from_euler("xyz", [.1, -.12, -.7]).apply(pivot)
    np.testing.assert_allclose(shoulder[0], expected)
    np.testing.assert_allclose(gaps, [.5])


def test_alternatives_prefer_3d_reserve_and_do_not_repeat_old_or_adjacent_poses():
    poses = np.array([[0.,0.,0.,math.pi],[.05,.05,0.,math.pi], [.3,.3,0.,math.pi], [.6,.6,0.,math.pi]])
    shoulders = np.array([[0.,0.,.44], [.05,0.,.44], [.3,0.,.08], [.6,0.,0.]])
    grasp = [0.,0.,.9]
    old = {park_key([0.,0.,-math.pi])}
    selected = alternatives(poses, np.arange(len(poses)), np.zeros(4), shoulders, grasp, .58, np.zeros(4), old, 6)
    assert [p["sample_index"] for p in selected] == [1, 2, 3]
    assert selected[0]["spatial_shoulder_distance_m"] > abs(shoulders[1,2]-grasp[2])
    adjacent = alternatives(poses, np.arange(len(poses)), np.zeros(4), shoulders, grasp, .58,
                            np.zeros(4), set(), 6)
    assert [p["sample_index"] for p in adjacent] == [0, 2, 3]


def test_batch_spreads_trees_and_keeps_a_retry_without_discarding_others():
    def r(site, tree, sector, cost, retry=0, status="untested_candidate_poses"):
        return dict(site=site, tree=tree, sector=sector, prior_arm_tested_poses=retry,
                    status=status, atlas_parks=[dict(rank_cost=cost)])
    rows = [r("a",1,1,.1), r("b",1,1,.2), r("c",2,2,.2), r("d",3,3,.3), r("e",4,3,.4),
            r("f",5,2,.6,3), r("g",6,2,.01,0,"captured_on_full_route")]
    assert shortlist(rows,5) == ["a", "c", "d", "e", "f"]
