from types import SimpleNamespace

import numpy as np

from .build_orchard_correction_corpus import in_recovery


def window(stamp, translation=.001):
    actions = np.zeros((16, 7))
    actions[:, 0] = translation
    return SimpleNamespace(stamp_ns=stamp, actions=actions)


def test_recovery_excludes_staging_and_blocks_crossing_the_end_of_the_teacher_action():
    begin, end = 2_000_000_000, 8_000_000_000
    assert in_recovery(window(1_600_000_000), begin, end) is None
    assert in_recovery(window(2_000_000_000), begin, end) == "correction_onset"
    assert in_recovery(window(4_500_000_000), begin, end) == "correction_motion"
    assert in_recovery(window(6_500_000_000), begin, end) is None


def test_stationary_recovery_windows_are_not_used_as_motion_targets():
    assert in_recovery(window(2_000_000_000, 0.), 2_000_000_000, 8_000_000_000) is None
