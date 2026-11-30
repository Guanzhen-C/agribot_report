"""Keep grouped poses exact and validate every assigned fruit independently."""

from .full_orchard_batch_queue import group_parks
from .full_orchard_grouped_parks import certify_groups, round_robin, shared_options


def at(arc, x=None):
    return dict(arc_m=arc, pose=[arc if x is None else x, 3., 0.], rank_cost=.10)


def proposal(park, sites):
    return dict(sites=sites, choices=[dict(park=park, same_lane_gap_m=.06, rank=[-len(sites), .06])])


def result(park, passing):
    return dict(park=park, state="complete_chain_found",
                perturbations=[dict(labels=[1]*4 if i in passing else [1, 1, 0, 1]) for i in range(2)])


def report(*rows):
    return dict(results=[dict(site=site, parks=[p], passing=[p]) for site, p in rows])


def test_common_geometry_joins_only_exact_route_pose():
    common = at(6.)
    near = at(6., 6.00001)
    atlas = dict(sites=[dict(site="a", atlas_parks=[common]), dict(site="b", atlas_parks=[common, near]),
                        dict(site="c", atlas_parks=[near])])
    outcome = shared_options(atlas, [], {"a", "b", "c"}, lambda _: .09)
    assert {tuple(group["sites"]) for group in outcome} == {("a", "b"), ("b", "c")}
    assert all(len(group["choices"]) == 1 for group in outcome)


def test_common_safe_perturbation_is_required_and_failed_pose_excluded():
    park = at(6.)
    rows = [proposal(park, ["a", "b", "c"])]
    arm = report(("a", result(park, {0})), ("b", result(park, {1})), ("c", result(park, {0, 1})))
    ready, selected = certify_groups(rows, arm, {}, {"a", "b", "c"}, 6, 8.)
    assert {tuple(r["sites"]) for r in ready} == {("a", "c"), ("b", "c")}
    assert len(selected) == 1
    assert certify_groups(rows, arm, {"c": [park["pose"]]}, {"a", "b", "c"}, 6, 8.) == ([], [])


def test_qualified_fruit_keep_independent_identity_at_single_planner_stop():
    park = at(6.)
    rows = [proposal(park, ["a", "b", "c"])]
    arm = report(*[(site, result(park, {0})) for site in ("a", "b", "c")])
    _, selected = certify_groups(rows, arm, {}, {"a", "c"}, 6, 8.)
    assert selected[0]["common_perturbations"] == [0]
    pins = [selected[0]["park"]] * len(selected[0]["sites"])
    assert group_parks(selected[0]["sites"], [[p] for p in pins], [0, 0]) == [park | dict(sites=["a", "c"])]


def test_proposal_budget_distributes_disjoint_fruit_over_route():
    groups = [proposal(at(8.), ["a", "b"]), proposal(at(16.), ["a", "c"]),
              proposal(at(90.), ["d", "e"]), proposal(at(180.), ["f", "g"])]
    assert [r["sites"] for r in round_robin(groups, 4)] == [["a", "b"], ["d", "e"]]
