"""Run a real isolated installed-app research lifecycle using a supplied OHLCV copy.

Run with the package's Python, in a graphical session (Xvfb is also supported).
The output directory must be new. Existing application data is never opened.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--app', type=Path, required=True)
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=900)
    return parser.parse_args()


async def verify(args):
    engine_path = str(args.engine.resolve())
    sys.path.insert(0, engine_path)
    os.environ['PYTHONPATH'] = engine_path
    from btc_select.app import Desktop
    from btc_select.research.snapshots import write_json

    root = args.output.resolve()
    if root.exists():
        raise ValueError('Output must be a new directory, to preserve existing data')
    root.mkdir(parents=True)
    started = time.monotonic()
    timeline = []

    def record(event, **data):
        timeline.append({'event': event, 'seconds': round(time.monotonic() - started, 3), **data})
        print(event, json.dumps(data, ensure_ascii=False), flush=True)
        write_json(root / 'verification-timeline.json', timeline)

    app = Desktop(root)
    try:
        target = app.history._feather_path('BTC')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.history, target)
        app.data['BTC'] = {'count': len(app.history.read('BTC')), 'status': 'synced', 'gaps': 0}
        app.store.put('watchlist', [])
        write_json(root / 'window.json', {'visible': False})
        config = {'features': {'czsc': False}, 'windows': ['1y'],
                  'search': {'strategy_trials': 0, 'xgb_trials': {'B': 0, 'S': 0}, 'seed': 42},
                  'resources': {'threads': 1, 'max_runtime_seconds': args.timeout, 'max_disk_bytes': 100000000}}
        study = await app.handle('research', {'action': 'study.create', 'symbol': 'BTC', 'strategy': 'Baseline',
                                            'config': config, 'budget': {'max_runs': 6, 'max_trials': 10,
                                            'max_threads': 1, 'max_runtime_seconds': args.timeout * 4,
                                            'max_disk_bytes': 600000000}})
        grant = await app.handle('research', {'action': 'grant.create', 'study_id': study['study_id']})
        while app.research.jobs.tasks:
            await asyncio.sleep(0.5)
        baseline = app.research.repository.run(study['study_id'], study['baseline_id'])
        assert baseline['status'] == 'completed', baseline
        record('baseline_completed', snapshot_id=study['snapshot_id'], bars=app.data['BTC']['count'],
               baseline_id=study['baseline_id'], runtime_seconds=baseline['runtime_seconds'])
    finally:
        await app.close()

    environment = {**os.environ, 'BTC_SELECT_DATA': str(root), 'BTC_SELECT_GRANT': grant['path'],
                   'PYTHONUTF8': '1', 'PYTHONNOUSERSITE': '1'}
    log = (root / 'desktop.log').open('a')
    desktop = None

    def cli(*commands, expected=0):
        response = subprocess.run([str(args.cli), *commands, '--json'], env=environment,
                                  capture_output=True, text=True, timeout=35, check=False)
        payload = json.loads(response.stdout)
        assert response.returncode == expected, (commands, response.returncode, payload)
        assert payload['ok'] == (expected == 0), payload
        return payload.get('result', payload.get('error'))

    def launch():
        process = subprocess.Popen([str(args.app)], env=environment, stdout=log, stderr=log)
        deadline = time.monotonic() + 50
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError('Desktop exited, inspect desktop.log')
            try:
                cli('capabilities')
                return process
            except (AssertionError, ValueError):
                time.sleep(0.3)
        process.terminate()
        process.wait(timeout=15)
        raise TimeoutError('Installed desktop control endpoint did not become ready')

    def await_run(run_id, statuses):
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            run = cli('experiment', 'get', run_id)
            if run['status'] in statuses:
                return run
            if run['status'] in {'failed', 'interrupted'}:
                raise AssertionError(run)
            time.sleep(0.4)
        raise TimeoutError(f'Experiment did not reach {statuses}')

    candidate = None
    try:
        desktop = launch()
        record('installed_cli_connected')
        assert cli('study', 'get')['baseline_id'] == study['baseline_id']
        variant = root / 'variant.json'
        write_json(variant, {'hypothesis': '固定 B 树深，安装包真实联调，无改善承诺',
                            'xgb': {'B': {'max_depth': 3}}})
        validated = cli('experiment', 'validate', '--file', str(variant))
        assert validated['config']['xgb']['B']['max_depth'] == 3
        result = cli('experiment', 'submit', '--file', str(variant), '--request-id', 'installed_variant')
        assert cli('experiment', 'submit', '--file', str(variant), '--request-id', 'installed_variant') == result
        candidate = result['run_id']
        cli('experiment', 'pause', candidate)
        assert cli('experiment', 'get', candidate)['status'] == 'paused'
        cli('experiment', 'resume', candidate)
        record('idempotent_submit_pause_resume', candidate_id=candidate)
        second = cli('experiment', 'submit', '--file', str(variant), '--request-id', 'installed_cancel')
        cli('experiment', 'cancel', second['run_id'])
        assert await_run(second['run_id'], {'cancelled'})['resumable']
        record('queued_experiment_cancelled')
        completed = await_run(candidate, {'completed'})
        report = cli('experiment', 'report', candidate, '--limit', '5')
        assert 'sealed_test' not in report and 'metrics' not in report
        compared = cli('experiment', 'compare', '--baseline', study['baseline_id'], '--candidate', candidate)
        assert compared['comparable'], compared
        recommendation = root / 'recommendation.json'
        write_json(recommendation, {'candidate_id': candidate, 'summary': '验证候选，仅核对流程',
                                   'risks': ['实验数量有限，未证明表现改善']})
        cli('recommendation', 'submit', '--file', str(recommendation), '--request-id', 'installed_rec')
        record('candidate_compared_recommended', runtime_seconds=completed['runtime_seconds'],
               report_total=report.get('total'), comparable=compared['comparable'])
    finally:
        if desktop and desktop.poll() is None:
            desktop.terminate()
            desktop.wait(timeout=20)
        log.close()

    # The installed desktop is stopped before opening the only SQLite writer again.
    app = Desktop(root)
    try:
        service = app.research_service()
        for number in (1, 2):
            evaluation = await app.handle('research', {'action': 'evaluation.start', 'study_id': study['study_id'],
                               'run_id': candidate, 'request_id': 'installed_eval_' + str(number)})
            while service.jobs.tasks:
                await asyncio.sleep(0.5)
            latest = service.repository.evaluations(study['study_id'])[0]
            assert latest['evaluation_id'] == evaluation['evaluation_id']
            assert latest['status'] == 'completed', latest
            assert latest['diagnostic'] == (number == 2), latest
            if number == 2:
                assert not latest.get('version'), latest
            repeated = await app.handle('research', {'action': 'evaluation.start', 'study_id': study['study_id'],
                               'run_id': candidate, 'request_id': 'installed_eval_' + str(number)})
            assert repeated['evaluation_id'] == latest['evaluation_id']
            record('independent_evaluation' if number == 1 else 'overlap_diagnostic',
                   metrics=latest.get('metrics'), version=latest.get('version'),
                   model_hash=latest.get('model_hash'), runtime_seconds=latest.get('runtime_seconds'))
        assert not app.store.db.execute('SELECT * FROM activations').fetchall()
        await app.handle('research', {'action': 'grant.revoke', 'study_id': study['study_id'], 'grant_id': grant['grant_id']})
        cli('capabilities', expected=4)
        record('authorization_revoked_no_activation')
        write_json(root / 'verification-result.json', {'status': 'passed', 'study_id': study['study_id'],
                   'baseline_id': study['baseline_id'], 'candidate_id': candidate, 'snapshot_id': study['snapshot_id']})
    finally:
        await app.close()


if __name__ == '__main__':
    asyncio.run(verify(parse_args()))
