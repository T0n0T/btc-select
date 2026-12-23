import json
from pathlib import Path

import pandas as pd
import pytest
import pytest_asyncio

from btc_select.app import Desktop
from btc_select.research.snapshots import digest, write_json


@pytest_asyncio.fixture
async def desktop(tmp_path):
    app = Desktop(tmp_path)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=96 * 821, freq="15min", tz="UTC"),
            "open": 100.0,
            "high": 103.0,
            "low": 97.0,
            "close": 101.0,
            "volume": 10.0,
        }
    )
    path = app.history._feather_path("BTC")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_feather(path)
    app.data["BTC"] = dict(count=len(frame), gaps=0, status="synced")
    service = app.research_service()
    # These tests verify admission, persistence, and authority without starting workers.
    # The separate live integration invokes actual training subprocesses.
    service.jobs.launch = lambda item, spec: write_json(service.jobs.directory(item) / "request.json", spec)
    yield app
    await app.close()


async def create(app):
    return await app.handle(
        "research",
        {
            "action": "study.create",
            "symbol": "BTC",
            "strategy": "Baseline",
            "config": {
                "features": {"czsc": False},
                "windows": ["1y"],
                "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}},
                "resources": {"threads": 1, "max_runtime_seconds": 100, "max_disk_bytes": 1000000},
            },
            "budget": {
                "max_runs": 4,
                "max_threads": 1,
                "max_trials": 10,
                "max_runtime_seconds": 1000,
                "max_disk_bytes": 10000000,
            },
        },
    )


async def authorize(app, study):
    grant = await app.handle("research", {"action": "grant.create", "study_id": study["study_id"]})
    secret = json.loads(Path(grant["path"]).read_text())

    async def agent(method, params=None, rid="request_1"):
        return await app.handle(
            "agent_request",
            {
                "protocol_version": 1,
                "grant_id": secret["grant_id"],
                "token": secret["token"],
                "request_id": rid,
                "method": method,
                "params": params or {},
            },
        )

    return grant, agent


@pytest.mark.asyncio
async def test_desktop_authorization_scope_dedup_and_revocation(desktop):
    study = await create(desktop)
    assert study["baseline_id"]
    grant, agent = await authorize(desktop, study)
    read = await agent("study.get")
    assert read["ok"]
    assert "snapshot" not in read["result"]
    assert not read["result"]["evaluations"]
    assert not read["result"]["grants"]
    response = await agent("experiment.validate", {"config": {"xgb": {"B": {"max_depth": 3}}}})
    assert response["ok"], response
    assert response["result"]["config"]["resources"]["threads"] == 1
    assert response["result"]["config"]["xgb"]["B"]["max_depth"] == 3
    response = await agent("experiment.submit", {"config": {}, "hypothesis": "对照"}, "submit_1")
    assert response["ok"], response
    assert await agent("experiment.submit", {"config": {}, "hypothesis": "对照"}, "submit_1") == response
    changed = await agent("experiment.submit", {"config": {}, "hypothesis": "不同"}, "submit_1")
    assert changed["error"]["code"] == "conflict"
    assert desktop.research.repository.usage(study["study_id"])["runs"] == 2
    for method in ("evaluation.start", "grant.create", "activate", "delete_data", "study.list"):
        denied = await agent(method)
        assert not denied["ok"]
    other = await agent("study.get", {"study_id": "study_other"})
    assert not other["ok"]
    _, second = await authorize(desktop, study)
    denied = await second("experiment.cancel", {"run_id": response["result"]["run_id"]})
    assert not denied["ok"]
    bad_version = await agent("experiment.validate", {"config": {"schema_version": 2}})
    assert bad_version["error"]["code"] == "invalid_config"
    await desktop.handle(
        "research", {"action": "grant.revoke", "study_id": study["study_id"], "grant_id": grant["grant_id"]}
    )
    assert not Path(grant["path"]).exists()
    assert (await agent("study.get"))["error"]["code"] == "unauthorized"
    assert not desktop.store.db.execute("SELECT * FROM models").fetchall()
    assert not desktop.store.db.execute("SELECT * FROM activations").fetchall()


@pytest.mark.asyncio
async def test_cumulative_budget_and_unknown_options_rejected_before_launch(desktop):
    study = await create(desktop)
    _, agent = await authorize(desktop, study)
    for config in (
        {"xgb": {"B": {"device": "cuda"}}},
        {"unexpected": 1},
        {"features": {"include": ["label_B"]}},
        {"resources": {"threads": 2}},
    ):
        response = await agent("experiment.submit", {"config": config}, "bad_1")
        assert not response["ok"], config
    for index in range(3):
        assert (await agent("experiment.submit", {"config": {}}, "run_" + str(index)))["ok"]
    response = await agent("experiment.submit", {"config": {}}, "one_more")
    assert response["error"]["code"] == "quota_exceeded"
    assert desktop.research.repository.usage(study["study_id"])["runs"] == 4


@pytest.mark.asyncio
async def test_report_tamper_and_noncompleted_runs_cannot_be_evaluated(desktop):
    study = await create(desktop)
    params = {
        "action": "evaluation.start",
        "study_id": study["study_id"],
        "run_id": study["baseline_id"],
        "request_id": "evaluate_1",
    }
    with pytest.raises(ValueError, match="已完成"):
        await desktop.handle("research", params)
    item = desktop.research.repository.run(study["study_id"], study["baseline_id"])
    report = {"selection": {"test": 1}}
    item.update(status="completed", report_hash=digest(report))
    with desktop.store.db:
        desktop.research.repository.save_run(item)
    directory = desktop.research.jobs.directory(item)
    write_json(directory / "research-report.json", {"selection": {"test": 2}})
    with pytest.raises(ValueError, match="报告内容"):
        await desktop.handle("research", params)

@pytest.mark.asyncio
async def test_close_cleanup_preserves_holdout_usage_and_revokes_grants(desktop):
    study = await create(desktop)
    grant, agent = await authorize(desktop, study)
    before = desktop.research.repository.run(study['study_id'], study['baseline_id'])
    with desktop.store.db:
        before['status'] = 'cancelled'
        desktop.research.repository.save_run(before)
        desktop.research.repository.db.execute(
            'INSERT INTO holdout_usage VALUES(?,?,?,0,1,1,?)',
            ('old_evaluation', study['study_id'], 'BTC', '{"holdout_used":true,"status":"completed"}'),
        )
    params = {'study_id': study['study_id']}
    closed = await desktop.handle('research', {'action':'study.close', **params})
    assert closed['status'] == 'closed'
    assert not Path(grant['path']).exists()
    assert (await agent('study.get'))['error']['code'] == 'unauthorized'
    cleaned = await desktop.handle('research', {'action':'study.cleanup', **params})
    assert cleaned['status'] == 'cleaned'
    assert not desktop.research.jobs.directory(before).exists()
    assert not (desktop.root/'research/snapshots'/study['snapshot_id']).exists()
    assert desktop.store.db.execute('SELECT COUNT(*) FROM holdout_usage').fetchone()[0] == 1

@pytest.mark.asyncio
async def test_paused_and_closed_studies_reject_submission_and_resume(desktop):
    study = await create(desktop)
    _, agent = await authorize(desktop, study)
    params = {'study_id': study['study_id']}
    paused = await desktop.handle('research', {'action':'study.pause', **params})
    assert paused['status'] == 'paused'
    assert not (await agent('experiment.submit', {'config':{}}, 'paused_submit'))['ok']
    resumed = await desktop.handle('research', {'action':'study.resume', **params})
    assert resumed['status'] == 'open'
    assert (await agent('experiment.submit', {'config':{}}, 'resumed_submit'))['ok']
    await desktop.handle('research', {'action':'study.close', **params})
    with pytest.raises(ValueError):
        await desktop.handle('research', {'action':'experiment.resume', **params, 'run_id':study['baseline_id']})

@pytest.mark.asyncio
async def test_validation_reports_eligible_windows_and_rejects_empty_choices(desktop):
    study = await create(desktop)
    _, agent = await authorize(desktop, study)
    read = (await agent("study.get"))["result"]
    assert read["available_windows"] == ["1y", "full"]
    for raw in ({"windows": ["3y"]}, {"features": {"include": ["%-not-a-feature"]}}):
        result = await agent("experiment.validate", {"config": raw})
        assert result["error"]["code"] == "invalid_config"
    result = await agent("experiment.validate", {"config": {
        "search": {"xgb_trials": {"B": 4}}, "xgb": {"B": {"max_depth": 3}},
    }})
    assert result["result"]["trials_requested"] == 0

@pytest.mark.asyncio
async def test_cleanup_failure_preserves_run_state(desktop, monkeypatch):
    study = await create(desktop)
    params = {'study_id': study['study_id']}
    await desktop.handle('research', {'action': 'study.close', **params})

    def deny_delete(directory, ignore_errors=False):
        if not ignore_errors:
            raise PermissionError('artifact is read-only')

    monkeypatch.setattr('btc_select.research.service.shutil.rmtree', deny_delete)
    with pytest.raises(PermissionError):
        await desktop.handle('research', {'action': 'study.cleanup', **params})
    current = await desktop.handle('research', {'action': 'study.get', **params})
    assert current['status'] == 'closed'
    run = desktop.research.repository.run(study['study_id'], study['baseline_id'])
    assert run['status'] != 'cleaned'


@pytest.mark.asyncio
async def test_budget_cannot_shrink_below_active_reservations(desktop):
    study = await create(desktop)
    params = {'study_id': study['study_id']}
    with pytest.raises(ValueError, match='已用|预留'):
        await desktop.handle('research', {'action': 'study.update_budget', **params,
                             'budget': {**study['budget'], 'max_runtime_seconds': 50}})
    current = await desktop.handle('research', {'action': 'study.get', **params})
    assert current['budget'] == study['budget']


@pytest.mark.asyncio
async def test_agent_can_shorten_but_not_expand_history_or_request_impossible_windows(desktop):
    from test_training import _make_structured_ohlcv

    frame = _make_structured_ohlcv(days=1800, start="2019-12-21")
    frame.to_feather(desktop.history._feather_path("BTC"))
    study = await create(desktop)
    assert study["snapshot"]["research_bars"] == (1095 - 365) * 96
    assert set(study["available_windows"]) == {"full", "1y"}
    _, agent = await authorize(desktop, study)
    limits = (await agent("capabilities"))["result"]["config"]["history_days"]
    assert limits["study_limit"] == 1095
    params = {"config": {"history_days": 900}}
    response = await agent("experiment.validate", params)
    assert response["ok"] and response["result"]["config"]["history_days"] == 900
    assert {"field": "history_days", "before": 1095, "after": 900} in response["result"]["changes"]
    for bad in ({"history_days": 2000}, {"history_days": 820, "windows": ["2y"]}):
        reply = await agent("experiment.validate", {"config": bad})
        assert reply["error"]["code"] == "invalid_config"
    submitted = await agent("experiment.submit", params, "range_1")
    assert submitted["result"]["config"]["history_days"] == 900


@pytest.mark.asyncio
async def test_reused_holdout_still_registers_model_as_exploratory_and_hides_info_from_agent(
    desktop, monkeypatch
):
    from btc_select.ml import model_packages
    from btc_select.research.service import model_digest

    study = await create(desktop)
    desktop.store.add_model("BTC", "Baseline", "prior_model", 1, {
        "sealed_test": {
            "start": study["snapshot"]["sealed_start"],
            "end": study["snapshot"]["end_exclusive"],
        }
    })
    desktop_view = await desktop.handle("research", {"action": "study.get", "study_id": study["study_id"]})
    assert desktop_view["holdout_status"] == "overlap"
    assert desktop_view["holdout_info"]["count"] == 1
    assert desktop_view["holdout_info"]["sources"] == ["prior_model"]

    _, agent = await authorize(desktop, study)
    agent_view = await agent("study.get")
    assert "holdout_status" not in agent_view["result"]
    assert "holdout_info" not in agent_view["result"]

    item = {
        "evaluation_id": "eval_overlap_1",
        "study_id": study["study_id"],
        "run_id": study["baseline_id"],
        "symbol": "BTC",
        "config": study["config"],
        "diagnostic": True,
        "overlap_count": 1,
        "overlap_sources": ["prior_model"],
        "holdout_used": True,
        "start_ms": 1,
        "end_ms": 2,
    }
    directory = desktop.research.jobs.directory(item)
    side_b = directory / "side_B"
    side_b.mkdir(parents=True)
    (side_b / "inference.json").write_text('{"ok":true}', encoding="utf-8")
    item["model_hash"] = model_digest(directory)
    monkeypatch.setattr(
        model_packages,
        "validate_model_inference",
        lambda _dir: {"sides": {"B": {"status": "trained"}, "S": {"status": "insufficient"}}},
    )
    await desktop.research.evaluated(item, {"metrics": {"B": {"50": {"passed": True}}}}, directory)
    assert item["status"] == "completed"
    assert item["version"] == "eval_overlap_1"
    assert "探索性" in item["message"]
    assert desktop.store.get_model_by_version("eval_overlap_1") is not None
    assert not desktop.store.db.execute("SELECT * FROM activations").fetchall()
