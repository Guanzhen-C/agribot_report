from types import SimpleNamespace

import numpy as np
import pytest

from .continuous_resample_live import bounded_resample


@pytest.mark.parametrize("minimum, count", [(0, 8), (8, 16), (32, 32)])
def test_only_native_accepted_samples_are_selected(minimum, count):
    source = [np.full((16, 7),i/1000) for i in range(32)]
    sample = iter(source)
    collision_checks = []

    def compile(action, native_collision):
        i = round(float(action[0,0])*1000)
        if native_collision:
            collision_checks.append(i)
            if i < minimum:
                raise RuntimeError("native collision")
        return SimpleNamespace(segments=[None])

    result, details = bounded_resample(lambda:next(sample), compile, 32)
    assert details["count"] == count
    assert len(details["kinematic"]) == count
    assert all(r["candidate"] == i for i,r in enumerate(details["kinematic"]))
    assert len(details["collision"]) == len(collision_checks)
    selected = details["selected"]
    if minimum == 32:
        assert result is None and selected is None and len(collision_checks) == count
    else:
        assert minimum <= selected < minimum + 8 and selected in collision_checks
        np.testing.assert_array_equal(result,source[selected])
