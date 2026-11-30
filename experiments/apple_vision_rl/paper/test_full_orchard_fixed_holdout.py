"""A training extension cannot mix new captures from the frozen evaluation trees."""

import pytest

from .full_orchard_fixed_holdout import extend


def shot(name, tree):
    return dict(path=f"/capture/{name}/record.npz", site=name, tree=tree, source="full_route", run="/capture")


def test_extend_does_not_move_or_reuse_a_reserved_tree():
    original = dict(training=[shot("a", 1)], validation=[shot("b", 2)], test=[shot("c", 3)])
    new, reserved = shot("d", 4), shot("e", 3)
    groups, added, unused = extend(original, [*sum(original.values(), []), new, reserved])
    assert groups == original | dict(training=[*original["training"], new])
    assert added == [new] and unused == [reserved]


def test_prior_full_route_proof_and_unique_paths_are_required():
    original = dict(training=[shot("a", 1)], validation=[shot("b", 2)], test=[shot("c", 3)])
    with pytest.raises(ValueError, match="preserved unchanged"):
        extend(original, [shot("a", 5), shot("b", 2), shot("c", 3)])
    with pytest.raises(ValueError, match="twice"):
        extend(original, [*sum(original.values(), []), shot("a", 1)])
