from . import full_orchard_replay_gate as gate


def test_every_added_frame_is_replayed_with_the_same_old_action():
    old = [[0, 1, 2], [0, 1, 2]]
    new = [[0, 1, 2], [0, 1, 2]]
    schedule = list(gate.rehearsal_schedule(old, new, seed=7, steps=16))
    assert len(schedule) == 16
    assert all(len(batch) == 2 for batch in schedule)
    assert {(i,j) for batch in schedule for role,i,j in batch if role=="new"} == {
        (i,j) for i,row in enumerate(new) for j in range(len(row))}
    for batch in schedule[::2]:
        (_, i, j), (_, n, k) = batch
        assert old[i][j] == new[n][k]


def test_validation_whole_episode_completeness_has_priority():
    assert gate.score_key(dict(complete=2, correct=25)) > gate.score_key(dict(complete=1, correct=26))
