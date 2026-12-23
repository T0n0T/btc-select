import asyncio

import pytest

from btc_select.research.service import identifier
from btc_select.research.budget import QuotaExceeded, reserve, resolve_budget
from btc_select.research.jobs import ResearchJobs
from btc_select.research.store import ResearchStore, holdout_status
from btc_select.runtime.store import Store


def run(status="running", **updates):
    return dict(
        run_id="run_1",
        study_id="study_1",
        created=1,
        symbol="BTC",
        status=status,
        config={
            "strategy_params": {"ema_fast": {"min": 8, "max": 16}},
            "xgb": {"B": {"max_depth": {"min": 2, "max": 4}}, "S": {"max_depth": {"min": 2, "max": 4}}},
            "search": {"strategy_trials": 4, "xgb_trials": {"B": 3, "S": 3}},
            "resources": {"threads": 1, "max_runtime_seconds": 100, "max_disk_bytes": 1000000},
        },
        trials_used=3,
        trials_reserved=10,
        runtime_seconds=20,
        runtime_reserved=100,
        disk_bytes=10000,
        **updates,
    )


def test_ids_are_safe_and_work_with_generated_ids():
    assert identifier("study_0123") == "study_0123"
    for value in ("../run", "a/b", "", None, "x" * 129):
        with pytest.raises(ValueError):
            identifier(value)


def test_usage_does_not_double_count_reservations_and_resume(tmp_path):
    store = Store(tmp_path)
    repo = ResearchStore(store)
    item = run()
    with store.db:
        repo.save_run(item)
    usage = repo.usage("study_1")
    assert usage == dict(
        runs=1,
        trials=3,
        trials_reserved=7,
        runtime_seconds=20,
        runtime_reserved=80,
        disk_bytes=10000,
        disk_reserved=990000,
    )
    budget = resolve_budget(dict(max_runs=3, max_trials=20, max_runtime_seconds=200, max_disk_bytes=2000000))
    assert reserve(budget, usage, item["config"]) == (10, 100)
    item["status"] = "interrupted"
    with store.db:
        repo.save_run(item)
    usage = repo.usage("study_1")
    assert usage["trials_reserved"] == usage["runtime_reserved"] == usage["disk_reserved"] == 0
    budget.update(max_trials=10, max_runtime_seconds=100, max_disk_bytes=1000000)
    assert reserve(budget, usage, item["config"], resume=True, existing=item) == (10, 100)
    with pytest.raises(QuotaExceeded):
        reserve(budget, usage, item["config"])
    store.db.close()


def test_upgrade_backup_and_unknown_legacy_usage_survive_restart(tmp_path):
    store = Store(tmp_path)
    store.add_model("BTC", "Baseline", "old", 1, {})
    store.put("watchlist", ["BTC"])
    repo = ResearchStore(store)
    assert store.path.with_suffix(".before-research.sqlite3").is_file()
    assert holdout_status(store.db, "BTC", 100, 200) == "unknown"
    assert holdout_status(store.db, "ETH", 100, 200) == "unused"
    with store.db:
        repo.save_run(run())
    store.db.close()
    store = Store(tmp_path)
    repo = ResearchStore(store)
    assert repo.run("study_1", "run_1")["status"] == "interrupted"
    assert store.get("watchlist", []) == ["BTC"]
    store.db.close()


def test_dedup_rejects_reused_ids_for_different_requests(tmp_path):
    store = Store(tmp_path)
    repo = ResearchStore(store)
    with store.db:
        repo.remember("grant_1", "request_1", "hash-a", {"run_id": "run_1"})
    assert repo.previous("grant_1", "request_1", "hash-a") == {"run_id": "run_1"}
    assert repo.previous("grant_2", "request_1", "hash-a") is None
    with pytest.raises(FileExistsError):
        repo.previous("grant_1", "request_1", "hash-b")
    store.db.close()


@pytest.mark.asyncio
async def test_cancel_before_first_scheduler_turn_is_persisted(tmp_path):
    store = Store(tmp_path)
    repo = ResearchStore(store)
    jobs = ResearchJobs(tmp_path, repo, None, lambda *args: None)
    item = run("queued")
    with store.db:
        repo.save_run(item)
    jobs.launch(item, {"test": True})
    jobs.control(item, "cancel")
    await asyncio.gather(*jobs.tasks.values(), return_exceptions=True)
    await asyncio.sleep(0)
    assert repo.run("study_1", "run_1")["status"] == "cancelled"
    assert repo.usage("study_1")["trials_reserved"] == 0
    assert not jobs.tasks
    assert not jobs.items
    store.db.close()
