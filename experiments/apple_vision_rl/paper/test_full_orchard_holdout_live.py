"""Keep parked closed-loop results separate from route capture and offline scores."""

from contextlib import nullcontext
from pathlib import Path

import pytest

from . import full_orchard_holdout_live as live
from .joint_stations import read, save


def test_freeze_rejects_a_test_tree_present_in_training(tmp_path):
    split = tmp_path / "split.json"
    fit = tmp_path / "fit"
    fit.mkdir()
    save(split, dict(schema=live.FIT_SCHEMA, inputs={}, groups={"training": [{"tree": 2}], "validation": [],
                                                                "test": [{"tree": 2}, {"tree": 3}]}))
    save(fit / "training_protocol.json", dict(original_split=str(split), inputs={}))
    save(fit / "phase_comparison.json", dict(inputs={}))
    with pytest.raises(ValueError, match="tree-disjoint"):
        live.freeze(split, fit, tmp_path / "registered")
    assert not (tmp_path / "registered").exists()


def test_run_reports_all_station_policy_pairs_and_preserves_failures(tmp_path, monkeypatch):
    common = dict(source="/original", wood_cache="/original/wood.json", park=[1., 2., 3.])
    stations = [dict(site="background_4", tree=2, **common), dict(site="background_475", tree=159, **common)]
    protocol = tmp_path / "protocol.json"
    save(protocol, dict(schema=live.SCHEMA, policies=live.POLICIES, stations=stations, inputs={},
                        checkpoints={name: str(tmp_path / name) for name in live.POLICIES[1:]}, scope="parked"))
    calls = []

    def execute(root, catalogue, station, trial, index, offset, *, adapter):
        assert catalogue == {key: common[key] for key in ("source", "wood_cache")}
        assert trial == {"context": None, "park": common["park"]} and offset == 0
        assert adapter == (None if root.name == "teacher" else tmp_path / root.name)
        calls.append((station["site"], root.name))
        path = root / station["site"]
        path.mkdir(parents=True)
        result = dict(episode=str(path), log=str(path / "console.log"))
        if root.name == "matched_flow" and index == 0:
            return result | dict(status="rejected", reason="Guard rejected CLOSE")
        save(path / "harvest.json", dict(events=[dict(event="task_action_executed", action="PREGRASP")]))
        return result | dict(status="accepted")

    monkeypatch.setattr(live.collect, "execute_trial", execute)
    monkeypatch.setattr(live.collect, "simulation_slot", nullcontext)
    live.run(protocol)
    result = read(tmp_path / "results.json")
    assert calls == [("background_4", name) for name in live.POLICIES] + [
        ("background_475", name) for name in ("teacher", "adjacent_physical_phases", "matched_flow")]
    assert result["planned"] == len(result["results"]) == 6
    assert result["summary"]["matched_flow"] == {"accepted": 1, "attempted": 2}
    assert result["results"][1]["reason"] == "Guard rejected CLOSE"
    assert Path(result["results"][0]["episode"]) / "harvest.json" in map(Path, result["results"][0]["inputs"])
    with pytest.raises(FileExistsError):
        live.run(protocol)
