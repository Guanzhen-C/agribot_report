"""Scene and arm failures must not silently exclude an original apple from new parks."""

from .full_orchard_atlas_retry import retry_candidates


def check(site, x, sign):
    park = dict(pose=[x, 1., 0.], arc_m=x)
    p = dict(park=park, state="complete_chain_found",
             perturbations=[dict(labels=[1]*4 if s == sign else [0, None, None, None]) for s in (0, 1)])
    return dict(site=site, tree=1, parks=[p], passing=[p])


def test_failed_or_wrong_direction_stops_reopen_search_with_history_retained():
    denied, wrong, ready = check("a", 4., 0), check("b", 7., 1), check("c", 9., 0)
    visits = [dict(site="a", status="pick_refused", park=dict(pose=[4.03, 1., .04]))]
    rows, reopened, reasons = retry_candidates([dict(results=[denied, wrong, ready])], visits, 0)
    assert reopened == ["a", "b"]
    assert [r["passing"] for r in rows] == [[], [], ready["passing"]]
    assert [r["parks"] for r in rows] == [p["parks"] for p in (denied, wrong, ready)]
    assert reasons == {"previous_driven_failure": 1, "no_supported_arrival_direction": 1}


def test_one_distinct_supported_pose_is_still_eligible_for_real_capture():
    rejected, alternate = check("a", 4., 0), check("a", 4.3, 0)
    visits = [dict(site="a", status="approach_aborted", park=dict(pose=[4.01, 1., 0.]))]
    rows, reopened, _ = retry_candidates([dict(results=[rejected]), dict(results=[alternate])], visits, 0)
    assert not reopened and len(rows) == 1
    assert rows[0]["passing"] == alternate["passing"]
    assert rows[0]["parks"] == [*rejected["parks"], *alternate["parks"]]
