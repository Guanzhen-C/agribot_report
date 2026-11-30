"""Offline regression for fresh-run accounting and reproduction baselines."""
import pytest

from tools.hil_recording import retest


def add_request(store, run, profile, stamp, campaign='gui-batch', source='Unity existing HIL start button'):
    retest.save(store / 'runs' / run / 'request.json', dict(run_id=run, profile=profile, requested_at=stamp,
        campaign=campaign, source=source, hardware_commands_from_recorder=False))


def test_begin_rejects_an_existing_directory_and_excludes_every_preexisting_id(tmp_path, monkeypatch):
    store = tmp_path / 'store'
    round_dir = tmp_path / 'fresh'
    old = '20261118T210000_11111111'
    add_request(store, old, retest.PROFILES[0], '2026-11-18T21:00:00+00:00')
    monkeypatch.setattr(retest, 'now', lambda: '2026-11-18T20:00:00+00:00')
    retest.begin(round_dir, 'recipe', store)
    marker = retest.read(round_dir / 'round.json')
    assert marker['excluded_run_ids'] == [old]
    assert retest.fresh_attempts(marker, store) == {}
    with pytest.raises(FileExistsError):
        retest.begin(round_dir, 'recipe', store)


def test_selects_latest_attempt_even_across_gui_campaigns_but_never_outside_window(tmp_path):
    first, second = retest.PROFILES[:2]
    add_request(tmp_path, '20261118T230000_00000000', first, '2026-11-18T23:00:00+00:00')
    add_request(tmp_path, '20261118T235900_11111111', first, '2026-11-18T23:59:00+00:00')
    add_request(tmp_path, '20261119T000100_22222222', first, '2026-11-19T00:01:00+00:00', 'after-midnight')
    add_request(tmp_path, '20261119T000500_33333333', second, '2026-11-19T00:05:00+00:00', 'after-midnight')
    add_request(tmp_path, '20261119T003000_44444444', second, '2026-11-19T00:30:00+00:00', 'next-round')
    marker = dict(started_at='2026-11-18T23:55:00+00:00', ended_at='2026-11-19T00:10:00+00:00', excluded_run_ids=[])
    assert retest.fresh_attempts(marker, tmp_path) == {
        first: ['20261118T235900_11111111', '20261119T000100_22222222'], second: ['20261119T000500_33333333']}


def test_missing_runs_cannot_pass_and_writes_reusable_records(tmp_path):
    (tmp_path / 'runs').mkdir()
    marker = dict(campaign='dry-run', started_at='2026-11-18T20:00:00+00:00', excluded_run_ids=[])
    report = retest.audit(marker, {}, tmp_path)
    assert report['passed'] is False
    assert report['counts']['未运行'] == 30
    assert len(report['reproduction']) == 5
    retest.finish(tmp_path, report)
    assert 'YL-FU-030' in (tmp_path / '30项测试记录.txt').read_text()
    assert (tmp_path / 'cases.csv').is_file()


def test_linked_or_non_gui_run_rejected(tmp_path):
    marker = dict(started_at='2026-11-18T20:00:00+00:00', excluded_run_ids=[])
    run = '20261118T210000_11111111'
    add_request(tmp_path, run, retest.PROFILES[0], '2026-11-18T21:00:00+00:00', source='other')
    with pytest.raises(ValueError, match='Unexpected new run entry'):
        retest.fresh_attempts(marker, tmp_path)
    (tmp_path / 'runs' / '20261118T220000_22222222').symlink_to(tmp_path / 'runs' / run, target_is_directory=True)
    marker['excluded_run_ids'] = [run]
    with pytest.raises(ValueError, match='linked run'):
        retest.fresh_attempts(marker, tmp_path)


def test_version_check_rejects_missing_or_changed_inputs(tmp_path):
    path = tmp_path / 'nav2.yaml'
    path.write_text('known')
    files = {'nav2.yaml': retest.sha(path)}
    retest.verify_files(tmp_path, files)
    path.write_text('changed')
    with pytest.raises(ValueError, match='nav2.yaml'):
        retest.verify_files(tmp_path, files)


def test_latest_failed_attempt_does_not_reuse_an_earlier_pass(tmp_path):
    profile = retest.PROFILES[0]
    first, last = '20261118T210000_11111111', '20261118T220000_22222222'
    add_request(tmp_path, first, profile, '2026-11-18T21:00:00+00:00')
    add_request(tmp_path, last, profile, '2026-11-18T22:00:00+00:00')
    retest.save(tmp_path / 'runs' / first / 'status.json', dict(phase='finished'))
    retest.save(tmp_path / 'runs' / last / 'status.json', dict(phase='failed'))
    marker = dict(campaign='dry-run', started_at='2026-11-18T20:00:00+00:00', excluded_run_ids=[])
    report = retest.audit(marker, {}, tmp_path)
    assert not report['passed']
    assert report['selected_runs'][profile] == last
    assert report['reproduction'][profile] == dict(state='failed', run_id=last)
