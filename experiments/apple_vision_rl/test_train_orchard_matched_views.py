from types import SimpleNamespace

import numpy as np

from .train_orchard_matched_views import matched_pairs, metrics


def test_matched_pairs_exclude_same_tree_split_and_incompatible_feedback():
    rows = [dict(tree=tree, split=split, stage="launch", scope=scope, tape=str(i), time_ns=0)
            for i, (tree, split, scope) in enumerate([
                (1, "train", "physical_complete"),
                (2, "train", "certified_pretransfer_only"),
                (1, "train", "physical_complete"),
                (3, "test", "physical_complete"),
                (4, "train", "physical_complete"),
                (5, "train", "route_replay"),
            ])]
    state = np.zeros((6, 14))
    state[:, 6] = 1
    state[4, 12] = .20
    action = np.zeros((6, 16, 7))
    action[:, :, 0] = np.array([1, -1, 1, -1, -1, -1])[:, None] * .01
    measured = SimpleNamespace(rows=rows, state=state, action=action, offsets=np.arange(24).reshape(6, 2, 2))
    assert matched_pairs(measured, "train", 1).tolist() == [[0, 1]]
    assert matched_pairs(measured, "test", 1).shape == (0, 2)


def test_view_assignment_metric_rejects_swapping_the_actual_images():
    truth = np.zeros((2, 2, 16, 7))
    truth[:, 0, :, 0] = .01
    truth[:, 1, :, 0] = -.01
    correct = metrics(truth, truth)
    wrong = metrics(truth[:, ::-1], truth)
    assert correct["prefer_matching_views"] == 2
    assert correct["direction_votes"] == correct["directional_cases"] == 6
    assert correct["matched_endpoint_mm"] == [0, 0, 0]
    assert wrong["prefer_matching_views"] == wrong["direction_votes"] == 0
