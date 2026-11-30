import numpy as np
import pytest

from .full_orchard_phase_adjacent_fit import schedule


def test_schedule_pairs_only_untampered_adjacent_frames_in_same_demonstration():
    demos = [np.arange(8), np.arange(7, -1, -1)]
    transitions = [(3,4), (4,5), (5,6), (6,7)]
    result = list(schedule(demos, 8, transitions, 123, 14))
    assert result == list(schedule(demos, 8, transitions, 123, 14))
    paired = [r for r in result if r["transition"] is not None]
    assert [r["transition"] for r in paired] == transitions+[transitions[0]]
    for row in paired:
        (e,i), (f,j) = row["indices"]
        assert e == f == 0 and j == i+1
        assert (demos[e][i], demos[f][j]) == row["transition"]


def test_ordered_but_non_adjacent_phases_cannot_train_a_pair():
    with pytest.raises(ValueError, match="measured adjacent"):
        list(schedule([np.arange(8)], 8, [(0,2)], 123, 6))
