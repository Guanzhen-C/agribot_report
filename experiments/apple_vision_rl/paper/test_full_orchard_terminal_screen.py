from . import full_orchard_terminal_screen as terminal


def test_terminal_screen_proposes_new_directions_across_both_sides_of_the_stem():
    old = [dict(checked=[dict(angle=[0., 0.], nominal=dict(labels=[0, None, None, None]))])]
    candidates = terminal.fresh(old)
    assert (0., 0.) not in candidates
    assert any(a < -2. and e < -.4 for a, e in candidates)
    assert any(a > 2. and e > .4 for a, e in candidates)
    assert len(candidates) == len(set(candidates)) == len(terminal.TERMINAL_ANGLES)-1


def test_terminal_pose_is_only_a_hint_for_one_entire_chain(monkeypatch):
    from . import chain_oracle

    first, retry = (0., -.2), (.3, .4)
    monkeypatch.setattr(chain_oracle, "frame_at_grasp", lambda *args: (None, tuple(args[-2:])))

    class Oracle:
        start_valid = True
        ik_sec = .32
        grasp = object()
        shoulder = stem = start = None
        current = None

        def ik(self, target, angle, seed):
            assert target is self.grasp
            if angle == retry and self.current == 2:
                raise chain_oracle.NoPlan("Short terminal hint failed")

        def check(self, *angle):
            invalid = self.current == 2 and angle == first
            return dict(labels=[1, 0, None, None] if invalid else terminal.PASS)

    oracle = Oracle()
    park = dict(models=[0, 1, 2, 3], route_offset_m=.1, terminal_angles=[first, retry])
    result = terminal.inspect_park(oracle, lambda _, base: setattr(oracle, "current", base), "original", park, 0, 7)
    assert oracle.ik_sec == .32
    assert result["state"] == "complete_chain_found" and result["angle"] == retry
    assert len(result["checked"]) == 2 and result["perturbations"][1]["labels"] is None
