from .full_orchard_selective_ingress import qualify_legs


def example():
    fixed = [[float(i), 0., 0.] for i in range(1, 24)]
    parks = [dict(sites=[f"background_{i}"], pose=[float(i) + .5, 0., 0.]) for i in (1, 2, 3)]
    return dict(start=[0., 0., 0.], fixed_waypoints=fixed,
                legs=[dict(passes=[i], harvest=park) for i, park in enumerate(parks, 1)] +
                [dict(passes=list(range(4, 24)), harvest=None)])


def test_defer_single_stop_and_recheck_merged_waypoints_from_last_admitted_pose():
    spec = example()
    checked = []

    def stop(start, leg):
        checked.append((start, leg["passes"]))
        return (None if leg["harvest"]["sites"] == ["background_2"] else leg), []

    admitted, issues, _ = qualify_legs(spec, stop, lambda *_: {"native": {"accepted": True}})
    assert checked == [(spec["start"], [1]), ([1.5, 0., 0.], [2]), ([1.5, 0., 0.], [2, 3])]
    assert [v["admitted"] for v in issues] == [True, False, True]
    assert [i for r in admitted for i in r["passes"]] == list(range(1, 24))
    assert admitted[1]["goals"] == [[2., 0., 0.], [3., 0., 0.], [3.5, 0., 0.]]


def test_a_vetoed_terminal_leg_never_produces_a_capture_route():
    admitted, choices, finish = qualify_legs(example(), lambda start, leg: (leg, []),
                                             lambda *_: {"native": {"accepted": False}})
    assert admitted is None
    assert all(r["admitted"] for r in choices)
    assert finish["native"]["accepted"] is False
