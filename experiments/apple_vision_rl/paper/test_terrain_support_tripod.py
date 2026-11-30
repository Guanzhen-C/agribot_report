import numpy as np
import pytest

from .terrain_support_tripod import upper_support_plane


WHEELS = np.array([[.30, .22], [.30, -.22], [-.30, .22], [-.30, -.22]])


def test_a_coplanar_ground_patch_keeps_its_exact_plane():
    xyz = np.column_stack([WHEELS, np.ones(4)])
    expected = np.array([.12, -.04, .07])
    assert np.allclose(upper_support_plane(WHEELS, xyz @ expected), expected)


def test_a_ridge_support_does_not_send_any_projected_wheel_through_the_ground():
    xyz = np.column_stack([WHEELS, np.ones(4)])
    heights = np.array([.12, .035, .038, .033])
    gap = xyz @ upper_support_plane(WHEELS, heights) - heights
    assert float(gap.min()) >= -1e-7
    assert np.count_nonzero(np.abs(gap) < 1e-7) >= 3


def test_missing_independent_support_is_not_silently_fitted():
    with pytest.raises(ValueError, match="nonpenetrating"):
        upper_support_plane(np.zeros((4, 2)), np.zeros(4))
