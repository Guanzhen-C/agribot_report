from types import SimpleNamespace

import numpy as np

from .continuous_native_lookahead_live import may_compare_future, select


def paths():
    chunks = np.zeros((4, 16, 7))
    chunks[..., 6] = .0178
    chunks[:, :, 0] = np.array([0., .001, .002, .008])[:, None]
    return chunks


def test_selects_another_exact_sample_only_after_real_and_shadow_checks(monkeypatch):
    from . import continuous_feasible_ensemble as ensemble

    monkeypatch.setattr(ensemble, "candidate_order", lambda _chunks, _support: [0, 1, 2])
    chunks = paths()
    checks = []

    def head(actions, native):
        checks.append((float(actions[0, 0]), native))
        if native and actions[0, 0] == .001:
            raise ValueError("native collision")
        return SimpleNamespace(segments=[{},{}])

    def future(actions, previous):
        assert len(previous.segments) == 2
        assert any(np.array_equal(actions, c[2:]) for c in chunks)
        if actions[0, 0] == 0.:
            raise ValueError("nothing feasible after prefix")
        return SimpleNamespace(segments=[{},{}],skipped=None)

    index, audit = select(chunks, .0178, head, future)
    assert audit["baseline"] == 0
    assert index == 2 and (.002, True) in checks
    assert audit["lookahead"] == [
        dict(candidate=0,real_prefix_segments=2,rejected="nothing feasible after prefix",future_segments=0),
        dict(candidate=2,real_prefix_segments=2,future_segments=2,last_refusal=None),
    ]


def test_never_forecasts_across_imminent_gripper_closure(monkeypatch):
    from . import continuous_feasible_ensemble as ensemble

    monkeypatch.setattr(ensemble, "candidate_order", lambda _chunks, _support: [0, 1, 2, 3])
    chunks = paths()
    chunks[0, 2, 6] = .011
    assert not may_compare_future(.009, chunks[1])
    assert not may_compare_future(.0178, chunks[0])

    def unreachable(*args):
        raise AssertionError("the hypothetical scene after closure is unknown")

    index, audit = select(chunks, .0178, lambda *_: SimpleNamespace(segments=[{}]), unreachable)
    assert index == audit["baseline"] == 0 and audit["lookahead"] == []
