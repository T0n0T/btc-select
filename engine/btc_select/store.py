"""One SQLite writer on the event loop. Large queries use private read-only connections."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .candles import STEP_MS


class Store:
    def __init__(self, root: Path):
        self.path = root / "state.sqlite3"
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS thresholds (time INTEGER PRIMARY KEY, tier INTEGER NOT NULL);
            INSERT OR IGNORE INTO thresholds VALUES (0,70);
            CREATE TABLE IF NOT EXISTS models (
                version TEXT PRIMARY KEY, symbol TEXT, strategy TEXT, created INTEGER, report TEXT
            );
            CREATE TABLE IF NOT EXISTS activations (
                symbol TEXT, time INTEGER, version TEXT, PRIMARY KEY(symbol,time)
            );
            CREATE TABLE IF NOT EXISTS cursors (
                symbol TEXT PRIMARY KEY, time INTEGER, trend TEXT, sent INTEGER
            );
            CREATE TABLE IF NOT EXISTS signals (
                symbol TEXT, time INTEGER, side TEXT, probability REAL, offline INTEGER,
                price REAL, version TEXT, atr REAL, result TEXT DEFAULT 'pending',
                PRIMARY KEY(symbol,time)
            );
            CREATE INDEX IF NOT EXISTS signals_by_time ON signals(time DESC, symbol);
            CREATE INDEX IF NOT EXISTS signals_by_result ON signals(result, time DESC, symbol);
        """)

    def _reader(self):
        db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    def get(self, name, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, name, value):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO settings VALUES (?,?)",
                (name, json.dumps(value, allow_nan=False)),
            )

    def thresholds(self):
        return dict(self.db.execute("SELECT time,tier FROM thresholds ORDER BY time").fetchall())

    def threshold(self):
        return self.db.execute("SELECT tier FROM thresholds ORDER BY time DESC LIMIT 1").fetchone()[0]

    def schedule_threshold(self, now, tier):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO thresholds VALUES (?,?)",
                (next_close(now), tier),
            )

    def add_model(self, symbol, strategy, version, created, report):
        with self.db:
            self.db.execute(
                "INSERT INTO models VALUES (?,?,?,?,?)",
                (
                    version,
                    symbol,
                    strategy,
                    created,
                    json.dumps(report, allow_nan=False),
                ),
            )

    def models(self, now):
        rows = self.db.execute(
            """
            WITH latest AS (
                SELECT symbol, MAX(time) AS time FROM activations WHERE time<=? GROUP BY symbol
            ), active AS (
                SELECT version FROM activations JOIN latest USING(symbol,time)
            )
            SELECT version, symbol, strategy, created,
                   version IN active AS active,
                   version IN (SELECT version FROM activations WHERE time>?) AS pending
            FROM models ORDER BY created DESC, version
            """,
            (now, now),
        )
        return [{**row, "active": bool(row["active"]), "pending": bool(row["pending"])} for row in rows]

    def model_metrics(self, symbol):
        with closing(self._reader()) as db:
            rows = db.execute(
                "SELECT version, json_extract(report, '$.metrics') FROM models WHERE symbol=?", (symbol,)
            )
            return {version: json.loads(metrics) for version, metrics in rows}

    def model_report(self, version):
        with closing(self._reader()) as db:
            row = db.execute("SELECT report FROM models WHERE version=?", (version,)).fetchone()
            if not row:
                raise ValueError("找不到该模型版本")
            return json.loads(row[0])

    def activate(self, symbol, version, now):
        model = self.db.execute(
            "SELECT report FROM models WHERE symbol=? AND version=?", (symbol, version)
        ).fetchone()
        if not model:
            raise ValueError("找不到该合约的模型版本")
        metrics = json.loads(model[0])["metrics"]
        tier = str(self.threshold())
        if not any(side[tier]["passed"] for side in metrics.values()):
            raise ValueError(f"该版本在 {tier}% 档没有通过验收的方向")
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO activations VALUES (?,?,?)",
                (symbol, next_close(now), version),
            )

    def timeline(self, symbol):
        return [
            dict(row)
            for row in self.db.execute(
                """
            SELECT time, version, strategy, report FROM activations JOIN models USING(version,symbol)
            WHERE symbol=? ORDER BY time""",
                (symbol,),
            )
        ]

    def cursor(self, symbol):
        row = self.db.execute("SELECT * FROM cursors WHERE symbol=?", (symbol,)).fetchone()
        return dict(row) if row else {"time": 0, "trend": "flat", "sent": False}

    def commit_bars(self, symbol, cursor, new, settled):
        with self.db:
            self.db.executemany(
                """INSERT OR IGNORE INTO signals
                (symbol,time,side,probability,offline,price,version,atr) VALUES (?,?,?,?,?,?,?,?)""",
                new,
            )
            self.db.executemany("UPDATE signals SET result=? WHERE symbol=? AND time=?", settled)
            self.db.execute(
                "INSERT OR REPLACE INTO cursors VALUES (?,?,?,?)",
                (symbol, cursor["time"], cursor["trend"], int(cursor["sent"])),
            )

    def live_signals(self, now, tier, watched):
        # Limit report lookups to current-bar alerts. Even a cached alert must pass
        # the selected tier and match the model active at display time.
        rows = self.db.execute(
            """
            SELECT s.* FROM signals s JOIN models m USING(symbol,version)
            WHERE s.time>? AND s.time<=? AND s.result='pending'
              AND s.probability * 100 + 1e-6 >= ?
              AND s.version = (
                  SELECT version FROM activations WHERE symbol=s.symbol AND time<=?
                  ORDER BY time DESC LIMIT 1
              )
              AND json_extract(m.report, '$.metrics.' || s.side || '.' || ? || '.passed') = 1
            ORDER BY s.symbol
            """,
            (now - STEP_MS, now, tier, now, tier),
        )
        return [{**r, "offline": bool(r["offline"])} for r in rows if r["symbol"] in watched]

    def signal_page(self, symbol=None, result=None, page=1, limit=50):
        page, limit = int(page), int(limit)
        if page < 1 or not 1 <= limit <= 100 or result not in (None, "pending", "hit", "miss"):
            raise ValueError("无效的信号筛选或分页参数")
        filters, args = [], []
        for column, value in (("symbol", symbol), ("result", result)):
            if value is not None:
                filters.append(column + "=?")
                args.append(value)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        with closing(self._reader()) as db:
            db.execute("BEGIN")
            symbols = [r[0] for r in db.execute("SELECT DISTINCT symbol FROM signals ORDER BY symbol")]
            counts = dict(
                db.execute("SELECT result, COUNT(*) FROM signals" + where + " GROUP BY result", args)
            )
            total = sum(counts.values())
            page = min(page, max(1, (total + limit - 1) // limit))
            rows = db.execute(
                "SELECT * FROM signals" + where + " ORDER BY time DESC, symbol LIMIT ? OFFSET ?",
                [*args, limit, (page - 1) * limit],
            )
            return dict(
                items=[{**r, "offline": bool(r["offline"])} for r in rows],
                counts=counts,
                total=total,
                symbols=symbols,
                page=page,
            )

    def pending(self, symbol):
        return [
            dict(row)
            for row in self.db.execute("SELECT * FROM signals WHERE symbol=? AND result='pending'", (symbol,))
        ]


def next_close(now):
    return (now // STEP_MS + 1) * STEP_MS
