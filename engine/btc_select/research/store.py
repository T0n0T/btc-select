"""Small transactional research records. Large artifacts stay outside the event loop."""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime

from ..runtime.candles import STEP_MS
from ..runtime.jobs import now_ms


def encode(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def install_schema(store):
    db = store.db
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_meta'").fetchone():
        return
    if db.execute("SELECT EXISTS(SELECT 1 FROM models) OR EXISTS(SELECT 1 FROM settings)").fetchone()[0]:
        backup = store.path.with_suffix(".before-research.sqlite3")
        if not backup.exists():
            tmp = backup.with_suffix(".tmp")
            with closing(sqlite3.connect(tmp)) as copy:
                db.backup(copy)
            os.replace(tmp, backup)
    db.executescript("""
        BEGIN;
        CREATE TABLE research_meta (schema_version INTEGER NOT NULL);
        INSERT INTO research_meta VALUES (1);
        CREATE TABLE studies (id TEXT PRIMARY KEY, created INTEGER NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE experiment_runs (
            id TEXT PRIMARY KEY, study_id TEXT NOT NULL, created INTEGER NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE INDEX runs_by_study ON experiment_runs(study_id, created DESC);
        CREATE TABLE research_grants (
            id TEXT PRIMARY KEY, study_id TEXT NOT NULL, token_hash TEXT NOT NULL,
            expires_at INTEGER NOT NULL, revoked INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE recommendations (
            id TEXT PRIMARY KEY, study_id TEXT NOT NULL, created INTEGER NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE research_requests (
            principal TEXT NOT NULL, request_id TEXT NOT NULL, request_hash TEXT NOT NULL,
            response TEXT NOT NULL, PRIMARY KEY(principal, request_id)
        );
        CREATE TABLE research_audit (
            at INTEGER, principal TEXT, action TEXT, study_id TEXT, object_id TEXT, outcome TEXT
        );
        CREATE TABLE holdout_usage (
            id TEXT PRIMARY KEY, study_id TEXT, symbol TEXT NOT NULL, start_ms INTEGER,
            end_ms INTEGER, diagnostic INTEGER NOT NULL, payload TEXT NOT NULL
        );
        CREATE INDEX holdout_by_symbol ON holdout_usage(symbol, start_ms, end_ms);
        COMMIT;
    """)
    with db:
        for row in db.execute("SELECT symbol,version,report FROM models"):
            record_previous(db, row["symbol"], row["version"], json.loads(row["report"]))


def record_previous(db, symbol, version, report):
    sealed = report.get("sealed_test") or {}
    dates = report.get("data_range") or {}
    if sealed.get("status") in {"skipped", "insufficient_history"}:
        return
    try:
        start = int(datetime.fromisoformat(sealed.get("start") or dates["sealed_start"]).timestamp() * 1000)
        end = (
            int(datetime.fromisoformat(sealed.get("end") or dates["sealed_end"]).timestamp() * 1000) + STEP_MS
        )
    except (TypeError, ValueError, KeyError):
        start = end = None
    db.execute(
        "INSERT OR IGNORE INTO holdout_usage VALUES(?,NULL,?,?,?,1,?)",
        ("legacy-" + version, symbol, start, end, encode({"status": "legacy", "version": version})),
    )


def holdout_summary(db, symbol, start_ms, end_ms, exclude=None):
    rows = db.execute(
        """SELECT id,start_ms,payload FROM holdout_usage WHERE symbol=? AND id<>?
           AND (study_id IS NULL OR json_extract(payload,'$.holdout_used')=1)
           AND (start_ms IS NULL OR (start_ms<? AND end_ms>?))
           ORDER BY rowid DESC""",
        (symbol, exclude or "", end_ms, start_ms),
    ).fetchall()
    if not rows:
        return {"status": "unused", "count": 0, "sources": []}
    sources = []
    for row in rows:
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            payload = {}
        label = payload.get("version") or row["id"]
        if isinstance(label, str) and label and label not in sources:
            sources.append(label)
        if len(sources) >= 5:
            break
    status = "overlap" if any(row["start_ms"] is not None for row in rows) else "unknown"
    return {"status": status, "count": len(rows), "sources": sources}


def holdout_status(db, symbol, start_ms, end_ms, exclude=None):
    return holdout_summary(db, symbol, start_ms, end_ms, exclude=exclude)["status"]


class ResearchStore:
    def __init__(self, store):
        install_schema(store)
        self.db = store.db
        # A previous process may have died before flushing its worker status.
        with self.db:
            for row in self.db.execute(
                """SELECT payload FROM experiment_runs
                WHERE json_extract(payload,'$.status') IN ('queued','running','paused')"""
            ).fetchall():
                run = json.loads(row[0])
                run.update(status="interrupted", message="引擎已重启，等待恢复", resumable=True)
                self.save_run(run)
            for row in self.db.execute(
                """SELECT id,payload FROM holdout_usage WHERE study_id IS NOT NULL
                AND json_extract(payload,'$.status') IN ('freezing','fitting','evaluating')"""
            ).fetchall():
                evaluation = json.loads(row["payload"])
                evaluation.update(status="interrupted", message="引擎已重启，仅可恢复同一冻结候选")
                self.save_evaluation(evaluation)

    def study(self, study_id):
        row = self.db.execute("SELECT payload FROM studies WHERE id=?", (study_id,)).fetchone()
        if row is None:
            raise LookupError("找不到研究")
        return json.loads(row[0])

    def studies(self, limit=50, offset=0):
        rows = self.db.execute(
            "SELECT payload FROM studies ORDER BY created DESC LIMIT ? OFFSET ?", (limit, offset)
        )
        return [json.loads(row[0]) for row in rows]

    def save_study(self, study):
        self.db.execute(
            """INSERT INTO studies VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload""",
            (study["study_id"], study["created"], encode(study)),
        )

    def save_run(self, run):
        self.db.execute(
            """INSERT INTO experiment_runs VALUES(?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET payload=excluded.payload""",
            (run["run_id"], run["study_id"], run["created"], encode(run)),
        )

    def run(self, study_id, run_id):
        row = self.db.execute(
            "SELECT payload FROM experiment_runs WHERE id=? AND study_id=?", (run_id, study_id)
        ).fetchone()
        if row is None:
            raise LookupError("研究中没有该实验")
        return json.loads(row[0])

    def runs(self, study_id, limit=50, offset=0):
        rows = self.db.execute(
            "SELECT payload FROM experiment_runs WHERE study_id=? ORDER BY created DESC LIMIT ? OFFSET ?",
            (study_id, limit, offset),
        )
        return [json.loads(row[0]) for row in rows]

    def usage(self, study_id):
        usage = dict(
            runs=0,
            trials=0,
            runtime_seconds=0,
            disk_bytes=0,
            trials_reserved=0,
            runtime_reserved=0,
            disk_reserved=0,
        )
        for row in self.db.execute("SELECT payload FROM experiment_runs WHERE study_id=?", (study_id,)):
            item = json.loads(row[0])
            usage["runs"] += 1
            usage["trials"] += item.get("trials_used", 0)
            usage["runtime_seconds"] += item.get("runtime_seconds", 0)
            usage["disk_bytes"] += item.get("disk_bytes", 0)
            if item["status"] in {"queued", "running", "paused"}:
                usage["trials_reserved"] += max(
                    0, item.get("trials_reserved", 0) - item.get("trials_used", 0)
                )
                usage["runtime_reserved"] += max(
                    0, item.get("runtime_reserved", 0) - item.get("runtime_seconds", 0)
                )
                usage["disk_reserved"] += max(
                    0, item["config"]["resources"]["max_disk_bytes"] - item.get("disk_bytes", 0)
                )
        return usage

    def save_evaluation(self, item):
        self.db.execute(
            """INSERT INTO holdout_usage VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, diagnostic=excluded.diagnostic""",
            (
                item["evaluation_id"],
                item["study_id"],
                item["symbol"],
                item["start_ms"],
                item["end_ms"],
                item["diagnostic"],
                encode(item),
            ),
        )

    def evaluations(self, study_id):
        rows = self.db.execute(
            "SELECT payload FROM holdout_usage WHERE study_id=? ORDER BY rowid DESC", (study_id,)
        )
        return [json.loads(row[0]) for row in rows]

    def recommendations(self, study_id):
        rows = self.db.execute(
            "SELECT payload FROM recommendations WHERE study_id=? ORDER BY created DESC LIMIT 50", (study_id,)
        )
        return [json.loads(row[0]) for row in rows]

    def audit(self, principal, action, study_id, object_id="", outcome="ok"):
        self.db.execute(
            "INSERT INTO research_audit VALUES(?,?,?,?,?,?)",
            (now_ms(), principal, action, study_id, object_id, outcome),
        )

    def previous(self, principal, request_id, request_hash):
        row = self.db.execute(
            "SELECT * FROM research_requests WHERE principal=? AND request_id=?", (principal, request_id)
        ).fetchone()
        if row is None:
            return None
        if row["request_hash"] != request_hash:
            raise FileExistsError("同一请求编号的内容与原请求不一致")
        return json.loads(row["response"])

    def remember(self, principal, request_id, request_hash, response):
        self.db.execute(
            "INSERT INTO research_requests VALUES(?,?,?,?)",
            (principal, request_id, request_hash, encode(response)),
        )
