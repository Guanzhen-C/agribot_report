"""Create and audit an independent, GUI-operated five-profile retest; never start HIL."""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from .audit import Evidence, evaluate_campaign
from .service import PROFILES, ROOT, STORE, now, read, save


RECIPE = Path(__file__).with_name('retest_baseline.json')
HIL_UNITS = ('agribot-app-hil*', 'agribot-hil-record-*')
RUN_ID = re.compile(r'\d{8}T\d{6}_[0-9a-f]{8}')


def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(root, files):
    for relative, digest in files.items():
        path = root / relative
        if not path.is_file() or sha(path) != digest:
            raise ValueError('Missing or changed reproduction input: ' + str(path))


def require_idle():
    state_file = ROOT / '.local/hil/state.json'
    if state_file.exists():
        state = read(state_file)
        if state.get('session_alive') or state['phase'] not in ('stopped', 'failed'):
            raise ValueError('Use the GUI to stop the previous HIL session before continuing.')
    units = subprocess.check_output(['systemctl', '--user', 'list-units', '--state=active,activating,deactivating',
                                     '--no-legend', '--no-pager', *HIL_UNITS], text=True, timeout=10)
    if units.strip():
        raise ValueError('Wait for the previous HIL runtime and recorder units to finish.')


def preflight(recipe):
    verify_files(ROOT, recipe['pc_files'])
    sys.path.insert(0, str(ROOT / 'tools/hil'))
    from backend import RuntimeBackend
    from catalog import firmware, profile
    from config import load, ssh_arguments

    require_idle()
    config = load()
    if config['remote_root'] != recipe['x5_root']:
        raise ValueError('The configured X5 workspace differs from the reviewed isolated HIL workspace.')
    device = recipe['x5_can_device']
    for flag in ('-c', '-r', '-w'):
        if subprocess.run(ssh_arguments(config, 'test', flag, device), timeout=15).returncode:
            raise ValueError('Bound X5 USB-CAN is missing or inaccessible: ' + device)
    with tempfile.TemporaryDirectory(prefix='agribot-retest-check-') as directory:
        backend = RuntimeBackend(config, directory, lambda *unused: None)
        for name in PROFILES:
            selected = profile(name)
            baseline = recipe['profiles'][name]
            scene = ROOT / '.local/hil/runtime' / selected['runtime']
            verify_files(scene, baseline['configuration'])
            backend.preflight(selected, firmware(selected['firmware']))
        backend.verify_real_runtime()

    # Compare deployed X5 artifacts without running them or changing the board.
    files = dict(recipe['x5_preflight_files'])
    for baseline in recipe['profiles'].values():
        for name, digest in baseline['x5_files'].items():
            if name in files and files[name] != digest:
                raise ValueError('Reference X5 builds differ across the five runs: ' + name)
            files[name] = digest
    for name in files:
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid relative X5 verification path')
    keys = sorted(files)
    command = ssh_arguments(config, 'sha256sum', '--', *(config['remote_root'] + '/' + key for key in keys))
    lines = subprocess.check_output(command, text=True, timeout=45).splitlines()
    if len(lines) != len(keys):
        raise ValueError('Incomplete X5 hash list')
    for key, line in zip(keys, lines):
        if line.split()[0] != files[key]:
            raise ValueError('X5 HIL build differs from the reference: ' + key)
    require_idle()


def existing_ids(store):
    return sorted(path.name for path in (store / 'runs').iterdir() if path.is_dir())


def begin(folder, recipe_hash, store=STORE):
    prior = existing_ids(store)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'round.json', dict(schema=1, campaign=folder.name, started_at=now(),
                                     baseline_sha256=recipe_hash, excluded_run_ids=prior))


def fresh_attempts(marker, store=STORE):
    start = dt.datetime.fromisoformat(marker['started_at'])
    end = dt.datetime.fromisoformat(marker['ended_at']) if 'ended_at' in marker else None
    excluded = set(marker['excluded_run_ids'])
    found = {profile: [] for profile in PROFILES}
    root = (store / 'runs').resolve()
    for path in root.iterdir():
        if path.name in excluded or not RUN_ID.fullmatch(path.name) or not (path / 'request.json').is_file():
            continue
        if path.is_symlink():
            raise ValueError('Unexpected linked run directory: ' + path.name)
        request = read(path / 'request.json')
        stamp = dt.datetime.fromisoformat(request['requested_at'])
        if stamp <= start or (end is not None and stamp > end):
            continue
        if request['run_id'] != path.name or request['profile'] not in found:
            raise ValueError('Unexpected new run identity: ' + path.name)
        if request.get('source') != 'Unity existing HIL start button' or request.get('hardware_commands_from_recorder') is not False:
            raise ValueError('Unexpected new run entry: ' + path.name)
        found[request['profile']].append((stamp, path.name))
    return {name: [run for _, run in sorted(rows)] for name, rows in found.items() if rows}


def artifact_hashes(attestation, profile):
    paths = {row['path']: row['sha256'] for ctrl in attestation['controllers'] for row in ctrl['libraries']}
    # The attestation lists orchard modules even for tractor runs. Only compare
    # modules used by the selected mission; the two orchard tasks are distinct.
    modules = ({'mission.py', 'async_trace.py'} if profile == 'ackermann_apple' else
               {'tracked_orchard_mission.py', 'async_trace.py', 'isobus_work_client.py'} if profile.startswith('tracked_') else set())
    for row in attestation['python_modules']:
        if row['name'] in modules:
            for key in ('source', 'installed'):
                paths[row[key]] = row[key + '_sha256']
    return paths


def compare_run(ev, baseline, x5_root):
    folder = ev.folder
    capture = ev.json('capture.json')
    if capture['run_id'] != folder.name or capture['completed'] is not True or capture['closed'] is not True or capture['errors']:
        raise ValueError('Run was not fully observed, stopped and archived')
    current = ev.json('configuration/manifest.json')['sha256']
    for name, digest in baseline['configuration'].items():
        if current.get(name) != digest:
            raise ValueError('Recorded run used a different configuration: ' + name)
    attestation = ev.json('runtime-attestation.json')
    if attestation['passed'] is not True or attestation['current'] != dict(run_id=folder.name, profile=ev.identifier):
        raise ValueError('Runtime attestation does not belong to this run')
    actual = {str(Path(path).relative_to(x5_root)): digest for path, digest in artifact_hashes(attestation, ev.identifier).items()}
    if actual != baseline['x5_files']:
        raise ValueError('Recorded run used a different X5 build')
    if baseline.get('pc_drive_sha256') and attestation.get('pc_drive_library', {}).get('sha256') != baseline['pc_drive_sha256']:
        raise ValueError('Recorded run used a different PC drive plugin')


def audit(marker, recipe, store=STORE):
    attempts = fresh_attempts(marker, store)
    report = evaluate_campaign(dict(campaign=marker['campaign'], profiles=attempts), store=store)
    reproduction, seals = {}, {}
    for profile in PROFILES:
        run = report['selected_runs'].get(profile)
        if not run:
            reproduction[profile] = dict(state='missing')
            continue
        folder = store / 'runs' / run
        state = read(folder / 'status.json')['phase'] if (folder / 'status.json').is_file() else 'queued'
        entry = reproduction[profile] = dict(state=state, run_id=run)
        if state == 'finished':
            try:
                ev = Evidence(folder, profile, run)
                ev.verify()
                compare_run(ev, recipe['profiles'][profile], recipe['x5_root'])
                seals[profile] = dict(run_id=run, evidence_json_sha256=sha(folder / 'evidence.json'))
                entry['state'] = 'matched'
            except (OSError, ValueError, KeyError, TypeError) as error:
                entry.update(state='mismatch', reason=str(error))
    report['technical_cases_passed'] = report['passed']
    report['passed'] = report['passed'] and len(seals) == len(PROFILES)
    report.update(round_started_at=marker['started_at'], attempts=attempts, reproduction=reproduction, evidence_seals=seals)
    return report


def finish(folder, report):
    save(folder / 'cases.json', report)
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['用例', '需求编号', '项目', '判定', '工况', '运行编号', '工况结论', '实测记录'])
    lines = ['控制器硬件在环独立复测', '批次：' + report['campaign'], '开始时间：' + report['round_started_at'],
             '整轮结论：' + ('通过' if report['passed'] else '未通过或尚未完成'),
             '逐条统计：' + json.dumps(report['counts'], ensure_ascii=False),
             '工况一致性：' + json.dumps(report['reproduction'], ensure_ascii=False), '']
    for case in report['records']:
        lines.append(f"{case['alias']} / {case['id']}  {case['title']}：{case['verdict']}")
        lines.append('判据：' + case['acceptance'])
        for row in case['results']:
            writer.writerow([case['alias'], case['id'], case['title'], case['verdict'], row['profile'],
                             row.get('run_id', ''), row['verdict'], row['observed']])
            lines.append(f"{row['profile']} [{row.get('run_id', '未运行')}] {row['verdict']}：{row['observed']}")
        lines.append('')
    (folder / 'cases.csv').write_text(stream.getvalue(), encoding='utf-8-sig')
    (folder / '30项测试记录.txt').write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'begin', 'status', 'finish'))
    parser.add_argument('--round', type=Path, help='Separate output directory; must not exist at begin')
    parser.add_argument('--bench-only', action='store_true', help='Confirm isolation from actual vehicles and actuators')
    args = parser.parse_args(argv)
    if args.action != 'preflight' and args.round is None:
        parser.error('--round is required')
    if args.action == 'begin' and not args.bench_only:
        parser.error('Confirm isolated bench using --bench-only.')
    recipe = read(RECIPE)
    if args.action in ('begin', 'preflight'):
        preflight(recipe)
        if args.action == 'begin':
            begin(args.round, sha(RECIPE))
        print(json.dumps(dict(preflight='passed', profiles=PROFILES, hardware_commands=False)))
        return 0
    marker = read(args.round / 'round.json')
    if marker['baseline_sha256'] != sha(RECIPE):
        raise ValueError('The reproduction baseline changed after this round began.')
    verify_files(ROOT, recipe['pc_files'])
    cutoff = now()
    candidate = dict(marker, ended_at=marker.get('ended_at', cutoff))
    report = audit(candidate, recipe)
    if args.action == 'finish':
        finish(args.round, report)
        if report['passed'] and 'ended_at' not in marker:
            save(args.round / 'round.json', candidate)
    keys = ('passed', 'technical_cases_passed', 'counts', 'reproduction')
    print(json.dumps({key: report[key] for key in keys}, ensure_ascii=False, indent=2))
    return 2 if args.action == 'finish' and not report['passed'] else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
