"""Independent arm collection guards and direction-aware navigation metrics."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .continuous_loaded_carry import checked_path
from .orchard_base_reverse_preflight import motion
from .orchard_stowed_collection import diverse, offset


def test_park_offsets_are_in_the_vehicle_frame():
    actual = offset([2.,3.,math.pi/2],[.025,.040,.035])
    assert actual == pytest.approx([1.96,3.025,math.pi/2+.035])


def test_batch_prefers_distinct_source_trees():
    data = [dict(site=f"background_{i}", tree=tree, fruit_xyz=[i,1.,.65],park=[i,0.,0.])
            for i,tree in enumerate([3,3,5,8,8])]
    chosen = diverse(data,4)
    assert len(chosen)==3
    assert {r["tree"] for r in chosen}=={3,5,8}
    assert chosen==diverse(list(reversed(data)),4)


def test_direction_is_relative_to_the_vehicle_heading():
    result = motion([[0.,0.,math.pi],[0.,0.,-math.pi],[-2.,0.,-math.pi],[-.5,0.,math.pi]])
    assert [r["direction"] for r in result["runs"]]==["forward","reverse"]
    assert result["forward_m"]==pytest.approx(2.)
    assert result["reverse_m"]==pytest.approx(1.5)


def test_loaded_interpolation_checks_interiors_not_only_endpoints():
    class Plant:
        def pose(self, q):
            return np.asarray(q[:3])*.1, Rotation.identity()

    endpoints = np.array([[0.]*6,[.1,0.,0.,0.,0.,0.]])
    points = endpoints[:,:3]*.1
    rotations = [Rotation.identity(),Rotation.identity()]
    valid = checked_path(Plant(),endpoints,points,rotations,lambda q: True)
    assert valid["checked_states"]>2
    with pytest.raises(RuntimeError,match="intersects"):
        checked_path(Plant(),endpoints,points,rotations,lambda q: not .04<q[0]<.06)
