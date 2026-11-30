from types import SimpleNamespace

from scipy.spatial.transform import Rotation

from .full_orchard_rejoin_plan import measured_rejoins, start_clear


def fake_grid(*, slot=None):
    return SimpleNamespace(config={"resolution": .05}, covers_footprint=(
        lambda pose, footprint: slot is None or not slot[0] < pose[0] < slot[1]))


def row(x, y, yaw=0., permitted=True):
    q = Rotation.from_euler("z", yaw).as_quat().tolist()
    return dict(permitted=permitted, pose=[x, y, 0., *q], sim_time_sec=1.)


def test_measured_lane_rejoin_obeys_direction_free_map_and_next_station():
    trace = [row(-2., 0.), row(3.2, 0., permitted=False), row(3.1, .24, yaw=1.1),
             row(3.2, .4), row(1.6, 1.2), row(1.7, .4), row(2.1, .4)]
    candidates = measured_rejoins([0., 0., 0.], trace, fake_grid(slot=(2., 2.2)), [], 2.5)
    assert [r["pose"] for r in candidates] == [[1.7, .4, 0.]]


def test_rejoin_checks_whole_departure_prefix_not_only_free_endpoint():
    path = [[0.,0.,0.],[.45,0.,0.],[1.0,0.,0.],[1.5,0.,0.],[2.,0.,0.],[3.,0.,0.]]
    assert start_clear(path, [2., 0., 0.], fake_grid(), [])["accepted"]
    stop = start_clear(path, [2., 0., 0.], fake_grid(slot=(.65,.7)), [])
    assert not stop["accepted"] and .65 < stop["first_blocked_pose"][0] < .7
    assert not start_clear(path, [2., 0., .6], fake_grid(), [])["accepted"]
