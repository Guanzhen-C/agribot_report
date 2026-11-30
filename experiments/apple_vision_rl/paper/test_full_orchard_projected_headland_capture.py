import pytest

from .full_orchard_projected_headland_capture import safe_prefix


def test_guard_requires_remaining_corner_points_in_order():
    park, one, two, three = [0., 0., 0.], [2., 0., 0.], [4., 0., 0.], [6., 0., 0.]
    required = [one, two, three]
    path = [two, park, one, two, three]
    assert safe_prefix(path, [park], 0, park, required) == path
    assert safe_prefix(path, required, 0, park, required) == path[:4]
    assert safe_prefix(path, required, 1, park, required) == path[:1]
    assert safe_prefix(path, required, 2, park, required) is None
    assert safe_prefix([park, one], required, 0, park, required) == []
    with pytest.raises(RuntimeError, match="approved"):
        safe_prefix(path, [three, two, one], 0, park, required)
