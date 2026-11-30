from . import full_orchard_angle_recovery as search


def test_fresh_angles_only_carry_forward_historical_angles_with_progress():
    failed, solved = (0., -.1), (.15, .18)
    angles = search.fresh_angles([(failed, 0), (solved, 4)], 21)
    assert len(set(angles)) == len(angles) == 21
    assert failed not in angles
    assert angles[0] == solved
    assert any(e < -.25 for _, e in angles) and any(e > .18 for _, e in angles)


def test_candidates_are_interleaved_across_route_sectors_and_approach_history():
    candidate = lambda site, arc, prefix, rank: dict(site=site, atlas_parks=[dict(
        arc_m=arc, prior_stage_prefix=prefix, rank_cost=rank)])
    rows = [candidate("a", 10., 1, .3), candidate("b", 30., 2, .4),
            candidate("c", 80., 0, .4), candidate("d", 210., 0, .6)]
    assert [r["site"] for r in search.choose_sites(rows, 3)] == ["a", "c", "d"]


class Oracle:
    start_valid = True

    def __init__(self, reports):
        self.base = None
        self.reports = reports
        self.calls = []

    def configure(self, site, base):
        assert site == "original_fruit"
        self.base = base

    def screen_approaches(self, angles):
        return [dict(angle=a, error="IK miss" if a == (.2, .1) else None) for a in angles]

    def check(self, *angle):
        self.calls.append((self.base, angle))
        return dict(labels=self.reports.get((self.base, angle), search.PASS))


def test_same_angle_must_complete_at_all_three_bases_and_ik_screen_does_not_veto():
    first, alternate = (0., -.1), (.2, .1)
    oracle = Oracle({(2, first): [1, 0, None, None]})
    park = dict(models=[0, 1, 2, 3], route_offset_m=.1, angle_proposals=[first, alternate])
    result = search.inspect_park(oracle, oracle.configure, "original_fruit", park, 0, 4)
    assert oracle.calls == [(i, a) for a in (first, alternate) for i in range(3)]
    assert result["state"] == "complete_chain_found"
    assert result["angle"] == alternate and result["perturbations"][1]["labels"] is None


def test_two_different_angles_are_not_combined_into_a_full_chain():
    first, alternate = (0., -.1), (.2, .1)
    oracle = Oracle({(2, first): [1, 0, None, None], (1, alternate): [1, 1, 0, None]})
    park = dict(models=[0, 1, 2, 3], route_offset_m=.1, angle_proposals=[first, alternate])
    result = search.inspect_park(oracle, oracle.configure, "original_fruit", park, 0, 4)
    assert result["state"] == "unresolved_common_approach"
    assert result["perturbations_passing"] == 0
