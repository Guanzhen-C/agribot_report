from pathlib import Path
from types import SimpleNamespace

import pytest

from . import full_orchard_guarded_frontier as frontier
from .approach_capture import fingerprints
from .full_orchard_dataset import SCHEMA
from .joint_stations import read, save


def test_verified_digest_cannot_claim_more_than_the_pinned_ledger(tmp_path):
    ledger, receipt = [tmp_path/name for name in ("ledger.json", "receipt.json")]
    clip = dict(site="background_2", path="some_clip.npz", steps=9, route_complete=True)
    save(ledger, dict(schema=SCHEMA, summary=dict(complete_route_samples=1, partial_samples=4),
                      sites={"background_2": dict(full_route=[clip])}))
    audit = dict(ledger=str(ledger), inputs=fingerprints([ledger]), summary=dict(
        complete_route_demos=1, original_fruit=1, partial=4, labeled_actions=9))
    save(receipt, audit)
    assert frontier.inspect_receipt(receipt)[3] == {clip["path"]: (clip["site"], 9)}
    bad = tmp_path/"bad.json"
    save(bad, audit | dict(summary=audit["summary"] | {"complete_route_demos": 2}))
    with pytest.raises(ValueError, match="disagree"):
        frontier.inspect_receipt(bad)


def test_no_training_if_all_new_samples_are_partial_or_held_out():
    split = dict(groups=dict(training=[dict(tree=3, path="train_old")],
        validation=[dict(tree=4, path="val_old")], test=[dict(tree=5, path="test_old")]))
    data = dict(sites={"old": dict(tree=3, full_route=[{"path": "train_old"}], partial=[{"path": "partial"}]),
                       "test": dict(tree=5, full_route=[{"path": "new_test"}])})
    assert not frontier.has_training_additions(data, split)
    data["sites"]["new"] = dict(tree=2, full_route=[{"path": "new_train"}])
    assert frontier.has_training_additions(data, split)


def test_batch_verifier_summary_advances_to_next_pass_without_summary_key_error(tmp_path, monkeypatch):
    def fake_fingerprints(paths):
        return {str(p): "fake-pin" for p in paths}

    a = SimpleNamespace(**{n: tmp_path/n for n in ("campaign", "frontier", "snapshot", "coverage", "wood", "output",
        "fixed_plugin", "brake_plugin", "previous_split", "previous_fit")})
    plans = [tmp_path/"plan1", tmp_path/"plan2"]
    sites = [["background_1"], ["background_2"]]
    save(a.frontier, dict(inputs={}, passes=[dict(plan=str(p), sites=s, inputs=fake_fingerprints([p]))
                  for p, s in zip(plans, sites, strict=True)]))
    monkeypatch.setenv("ROS_DOMAIN_ID", "99")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setattr(frontier, "inspect_receipt", lambda current: (dict(runs=[], inputs={}), None, None, {}))
    monkeypatch.setattr(frontier, "load_plan", lambda plan, allow_unloading: (dict(inputs={}), sites[plans.index(plan)]))
    monkeypatch.setattr(frontier, "fingerprints", fake_fingerprints)
    monkeypatch.setattr(frontier, "require_hashes", lambda pins: None)
    monkeypatch.setattr(frontier.shutil, "disk_usage", lambda path: SimpleNamespace(free=2*frontier.MIN_FREE_BYTES))
    monkeypatch.setattr(frontier, "build", lambda *args: None)
    fits = []
    monkeypatch.setattr(frontier, "fit_verified", lambda *args: fits.append(args))

    def capture(module, domain, argv):
        dest = Path(argv[argv.index("--output")+1]); dest.mkdir()
        save(dest/"mission.json", dict(status="complete_route"))
        return SimpleNamespace(returncode=0)

    def verify(previous, ledger, route, runs, output):
        site = sites[0] if previous == a.snapshot else sites[1]
        return dict(new_sites=site)

    monkeypatch.setattr(frontier, "isolated_command", capture)
    monkeypatch.setattr(frontier, "verify", verify)
    frontier.run(a)
    receipt = read(a.output/"campaign_receipt.json")
    assert len(receipt["attempts"]) == 2 and receipt["pending"] == []
    assert fits[0][0] == a.output/"pass_002/verified_snapshot.json"
