"""Authorized research lifecycle, sharing the existing desktop engine and writer."""

import asyncio
import hashlib
import hmac
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

from . import BUILTIN_STRATEGIES
from .jobs import now_ms
from .research_budget import QuotaExceeded, reserve, resolve_budget, trial_budget
from .research_jobs import ResearchJobs
from .research_store import ResearchStore, encode, holdout_summary
from .signals import TIERS
from .snapshots import create_snapshot, digest, write_json

READS = {
    "capabilities",
    "study.get",
    "study.list",
    "experiment.validate",
    "experiment.get",
    "experiment.list",
    "experiment.report",
    "experiment.trials",
    "experiment.compare",
}
EXTERNAL = READS - {"study.list"} | {
    "experiment.submit",
    "experiment.pause",
    "experiment.resume",
    "experiment.cancel",
    "recommendation.submit",
}
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")


class Forbidden(PermissionError):
    """Authenticated subject lacks permission for this operation."""


def remove_artifacts(directory):
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        if directory.exists():
            raise


def identifier(value):
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError("无效的对象或请求编号")
    return value


def engine_hash():
    base = Path(__file__).parent
    names = (
        "training.py",
        "strategy.py",
        "ma144_strategy.py",
        "ma_cross_strategy.py",
        "macd_deep_reversal_strategy.py",
        "price_action_strategies.py",
        "features.py",
        "signals.py",
        "validation.py",
        "experiment_config.py",
        "portable_model.py",
        "snapshots.py",
    )
    return digest(
        {
            name: hashlib.sha256((base / name).read_bytes()).hexdigest()
            for name in names
            if (base / name).is_file()
        }
    )


def model_digest(directory):
    files = {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.glob("side_*/*"))
        if p.is_file()
    }
    if not files:
        return digest({"status": "no_trained_directions"})
    return digest(files)


def millis(value):
    from datetime import datetime

    return int(datetime.fromisoformat(value).timestamp() * 1000)


def pagination(params):
    offset, limit = params.get("offset", 0), params.get("limit", 50)
    if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= 200:
        raise ValueError("分页需要非负 offset 和 1 至 200 的 limit")
    return offset, limit


class Research:
    def __init__(self, app):
        self.app = app
        self.root = app.root
        self.repository = ResearchStore(app.store)
        self.lock = asyncio.Lock()
        self.jobs = ResearchJobs(self.root, self.repository, app.jobs, app.mark)
        self.jobs.on_evaluated = self.evaluated
        self.jobs.on_freezing = self.freezing
        self.loaded = False
        (self.root / "research" / "grants").mkdir(parents=True, exist_ok=True, mode=0o700)

    def study(self, study_id, *, external=False):
        study = self.repository.study(identifier(study_id))
        study["usage"] = self.repository.usage(study_id)
        holdout_info = holdout_summary(
            self.repository.db,
            study["symbol"],
            millis(study["snapshot"]["sealed_start"]),
            millis(study["snapshot"]["end_exclusive"]),
        )
        study["holdout_status"] = holdout_info["status"]
        study["holdout_info"] = holdout_info
        if external:
            # An agent gets the research protocol and totals, never final acceptance feedback or grant paths.
            for key in ("snapshot", "holdout_status", "holdout_info", "strategy_hashes", "engine_hash"):
                study.pop(key, None)
            study["grants"] = []
            study["evaluations"] = []
            study["recommendations"] = []
        else:
            study["grants"] = [
                dict(
                    grant_id=r["id"],
                    path=str(self.grant_path(r["id"])),
                    expires_at=r["expires_at"],
                    revoked=bool(r["revoked"]),
                )
                for r in self.repository.db.execute(
                    "SELECT * FROM research_grants WHERE study_id=?", (study_id,)
                )
            ]
            study["evaluations"] = self.repository.evaluations(study_id)
            study["recommendations"] = self.repository.recommendations(study_id)
        return study

    def grant_path(self, grant_id):
        return self.root / "research" / "grants" / (identifier(grant_id) + ".json")

    def authorize(self, envelope):
        grant_id = identifier(envelope.get("grant_id"))
        token = envelope.get("token")
        if not isinstance(token, str) or not 32 <= len(token) <= 4096:
            raise PermissionError("研究授权无效")
        row = self.repository.db.execute("SELECT * FROM research_grants WHERE id=?", (grant_id,)).fetchone()
        if (
            not row
            or row["revoked"]
            or row["expires_at"] <= now_ms()
            or not hmac.compare_digest(hashlib.sha256(token.encode()).hexdigest(), row["token_hash"])
        ):
            raise PermissionError("研究授权无效、已到期或已撤销")
        if not self.grant_path(grant_id).is_file():
            raise PermissionError("研究授权文件不存在")
        return row

    async def agent_request(self, envelope):
        request_id = envelope.get("request_id")
        try:
            if envelope.get("protocol_version") != 1:
                raise ValueError("控制协议版本不受支持")
            identifier(request_id)
            method = envelope.get("method")
            if method not in EXTERNAL:
                raise Forbidden("该方法不在研究授权范围")
            grant = self.authorize(envelope)
            params = envelope.get("params", {})
            if not isinstance(params, dict):
                raise ValueError("params 必须是对象")
            if params.get("study_id", grant["study_id"]) != grant["study_id"]:
                raise Forbidden("无法访问其他研究")
            params = {**params, "study_id": grant["study_id"], "request_id": request_id}
            result = await self.handle(method, params, principal=grant["id"])
            self.authorize(envelope)
            if method in {
                "experiment.get",
                "experiment.list",
                "experiment.submit",
                "experiment.pause",
                "experiment.cancel",
                "experiment.resume",
            }:
                for item in result.get("items", [result]):
                    source = item.get("source")
                    if source != "desktop":
                        item["source"] = "self" if source == grant["id"] else "agent"
            return {"protocol_version": 1, "request_id": request_id, "ok": True, "result": result}
        except Exception as exc:
            code = (
                "quota_exceeded"
                if isinstance(exc, QuotaExceeded)
                else "forbidden"
                if isinstance(exc, Forbidden)
                else "unauthorized"
                if isinstance(exc, PermissionError)
                else "not_found"
                if isinstance(exc, LookupError)
                else "conflict"
                if isinstance(exc, FileExistsError)
                else "invalid_config"
                if isinstance(exc, (ValueError, TypeError, KeyError))
                else "internal"
            )
            message = str(exc) if code != "internal" else "研究请求失败，请在桌面检查运行状态"
            with self.repository.db:
                self.repository.audit(
                    str(envelope.get("grant_id", ""))[:128],
                    str(envelope.get("method", ""))[:128],
                    "",
                    outcome=code,
                )
            return {
                "protocol_version": 1,
                "request_id": request_id,
                "ok": False,
                "error": {"code": code, "message": message},
            }

    async def handle(self, action, params, *, principal="desktop"):
        if principal != "desktop" and action not in EXTERNAL:
            raise Forbidden("该方法不在研究授权范围")
        if not self.loaded:

            def load_modules():
                from . import experiment_config, research_reports, training

                return experiment_config, research_reports, training

            await asyncio.to_thread(load_modules)
            self.loaded = True
        # Reports and trial pages use immutable files/read-only SQLite connections.
        # Keep the mutation lock available for revocation and stop commands.
        if action in READS:
            return await self.dispatch(action, params, principal)
        async with self.lock:
            if principal != "desktop":
                grant = self.repository.db.execute(
                    "SELECT * FROM research_grants WHERE id=?", (principal,)
                ).fetchone()
                if not grant or grant["revoked"] or grant["expires_at"] <= now_ms():
                    raise PermissionError("研究授权已到期或撤销")
                if params.get("study_id") != grant["study_id"]:
                    raise Forbidden("无法访问其他研究")
            return await self.dispatch(action, params, principal)

    def resolve(self, raw, study):
        from .experiment_config import resolve_config

        if not isinstance(raw, dict):
            raise ValueError("实验配置必须是对象")
        raw = dict(raw)
        if raw.get("schema_version", 1) != 1:
            raise ValueError("实验配置版本不受支持")
        for key in ("study_id", "parent_run_id", "hypothesis", "request_id"):
            raw.pop(key, None)
        name = raw.get("strategy", study["strategy"])
        if name not in study["allowed_strategies"]:
            raise Forbidden("策略版本不在研究许可清单")
        path = self.strategy_path(study, name)
        baseline = dict(study["config"])
        # Resolve imported strategy parameters against its frozen snapshot, not a live plugin file.
        raw["strategy"] = str(path)
        baseline["strategy"] = str(self.strategy_path(study, study["strategy"]))
        config = resolve_config(raw, strategy=str(path), baseline=baseline)
        config["strategy"] = name
        if trial_budget(config) > study["budget"]["max_trials"]:
            raise QuotaExceeded("单次试验申请超过研究额度")
        available = study.get("available_windows", config["windows"])
        if config["history_days"] != baseline.get("history_days", "full"):
            import pandas as pd
            from .validation import build_rolling_folds, history_start

            days = config["history_days"]
            maximum = baseline.get("history_days", "full")
            if days != "full" and maximum != "full" and days > maximum:
                raise ValueError("history_days 不能超出研究快照范围，请创建更长区间的研究")
            snapshot = study["snapshot"]
            start = history_start(pd.Timestamp(snapshot["start"]), pd.Timestamp(snapshot["end_exclusive"]), days)
            periods = build_rolling_folds(start, pd.Timestamp(snapshot["sealed_start"]))
            available = {w for fold in periods for w in fold["eligible_windows"]}
        if not set(config["windows"]) & set(available):
            raise ValueError("所选训练窗口没有可用验证折，请增加历史或选择其他窗口")
        if name == "Baseline":
            from .features import feature_column_names
            features = config["features"]
            known = set(feature_column_names(use_czsc=features["czsc"] is not False))
            for column in (features["include"] or []) + features["exclude"]:
                if column not in known:
                    raise ValueError(f"特征列不存在或与 CZSC 设置不符 {column}")
            if not (set(features["include"] or known) - set(features["exclude"])):
                raise ValueError("实验不能使用空特征集")
        return config

    def strategy_path(self, study, name):
        if name in BUILTIN_STRATEGIES:
            return name
        return self.root / "research" / "studies" / study["study_id"] / (name + ".py")

    def spec(self, study, run, *, evaluation=False, selection=None):
        return {
            "data_dir": str(self.root),
            "snapshot_id": study["snapshot_id"],
            "symbol": study["symbol"],
            "strategy": run["config"]["strategy"],
            "strategy_hash": study["strategy_hashes"][run["config"]["strategy"]],
            "builtin_strategies": list(BUILTIN_STRATEGIES),
            "engine_hash": study["engine_hash"],
            "runtime_versions": study["runtime_versions"],
            "config": run["config"],
            "evaluation": evaluation,
            "selection": selection,
            "tier": study["tier"],
            "sealed_start": study["snapshot"]["sealed_start"],
            "principal": run.get("source", "desktop"),
            "rules_version": study["rules_version"],
        }

    def stage_strategy(self, study, run, directory):
        name = run["config"]["strategy"]
        if name not in BUILTIN_STRATEGIES:
            shutil.copyfile(self.strategy_path(study, name), directory / "strategy.py")

    async def dispatch(self, action, params, principal):
        from .experiment_config import capabilities, resolve_config
        from .research_reports import compare_reports, config_changes, project_report

        external = principal != "desktop"
        if action == "capabilities":
            info = await asyncio.to_thread(capabilities)
            if external:
                scope = self.repository.study(params["study_id"])
                allowed = scope["allowed_strategies"]
                info["strategies"] = {
                    name: info["strategies"][name] for name in allowed if name in info["strategies"]
                }
                for name in allowed:
                    if name not in BUILTIN_STRATEGIES:
                        from .strategy import declared_int_params

                        declared = await asyncio.to_thread(
                            declared_int_params, str(self.strategy_path(scope, name))
                        )
                        info["strategies"][name] = {
                            "label_version": scope["label_version"],
                            "acceptance_mode": scope["acceptance_mode"],
                            "strategy_params": {
                                k: {
                                    "type": "int",
                                    "min": v["low"],
                                    "max": v["high"],
                                    "default": v["default"],
                                    "searchable": v["optimize"],
                                }
                                for k, v in declared.items()
                            },
                        }
                info["history_days"].update(
                    default=scope["config"].get("history_days", "full"),
                    study_limit=scope["config"].get("history_days", "full"),
                )
                info["defaults"]["history_days"] = info["history_days"]["default"]
                info["strategy_names"] = allowed
                info["strategy_params"]["definitions"] = {
                    k: v["strategy_params"] for k, v in info["strategies"].items()
                }
            return {
                "protocol_version": 1,
                "methods": sorted(EXTERNAL),
                "config": info,
                "allowed_strategies": self.repository.study(params["study_id"])["allowed_strategies"]
                if external
                else list(BUILTIN_STRATEGIES),
                "budget": self.repository.study(params["study_id"])["budget"] if external else None,
                "available_threads": self.app.jobs.resources.max_threads,
                "limits": {"max_page": 200, "max_jobs": 2, "same_symbol_serial": True},
            }
        if action == "study.list":
            offset, limit = pagination(params)
            return {"items": [self.study(s["study_id"]) for s in self.repository.studies(limit, offset)]}
        if action == "study.create":
            symbol = params["symbol"]
            if symbol not in self.app.data:
                raise ValueError("请先下载合约连续历史")
            strategy = params.get("strategy", "Baseline")
            allowed = params.get("allowed_strategies", [strategy])
            if (
                not isinstance(allowed, list)
                or not allowed
                or strategy not in allowed
                or any(n not in self.app.strategies() for n in allowed)
                or len(allowed) > 30
            ):
                raise ValueError("请先导入并选定许可策略")
            tier = params.get("tier", 70)
            if type(tier) is not int or tier not in TIERS:
                raise ValueError("无效的研究档位")
            from .strategy import strategy_label_mode
            from .signals import resolve_label_spec

            def original(name):
                return name if name in BUILTIN_STRATEGIES else str(self.app.plugins / (name + ".py"))

            labels = await asyncio.to_thread(lambda: [strategy_label_mode(original(n)) for n in allowed])
            if len(set(labels)) != 1:
                raise ValueError("同一研究的策略必须使用相同标签规则")
            budget = resolve_budget(params.get("budget", {}))
            raw = {**params.get("config", {}), "strategy": original(strategy)}
            resources = {
                "threads": min(2, budget["max_threads"]),
                "max_runtime_seconds": min(1800, budget["max_runtime_seconds"]),
                "max_disk_bytes": min(200_000_000, budget["max_disk_bytes"]),
            }
            raw["resources"] = {**resources, **raw.get("resources", {})}
            config = await asyncio.to_thread(resolve_config, raw, strategy=original(strategy))
            config["strategy"] = strategy
            effective_label = resolve_label_spec(labels[0], config.get("label"))
            snapshot = await asyncio.to_thread(
                create_snapshot, self.root, await asyncio.to_thread(self.app.history.read, symbol), symbol,
                history_days=config["history_days"],
            )
            from .training import _runtime_versions
            from .validation import build_rolling_folds, summarize_window_eligibility
            import pandas as pd

            start, boundary = pd.Timestamp(snapshot["start"]), pd.Timestamp(snapshot["sealed_start"])
            folds = build_rolling_folds(start, boundary)
            window_eligibility, _ = summarize_window_eligibility(folds, start, boundary)
            available_windows = [k for k, v in window_eligibility.items() if v["status"] == "eligible"]
            if not set(config["windows"]) & set(available_windows):
                raise ValueError("基线所选窗口没有可用验证折")
            runtime_versions = _runtime_versions()
            study_id = "study_" + uuid4().hex
            folder = self.root / "research" / "studies" / study_id
            folder.mkdir(parents=True)
            hashes = {}
            for name in allowed:
                if name in BUILTIN_STRATEGIES:
                    hashes[name] = engine_hash()
                else:
                    text = Path(original(name)).read_text(encoding="utf-8")
                    (folder / (name + ".py")).write_text(text, encoding="utf-8")
                    hashes[name] = digest(text)
            study = {
                "study_id": study_id,
                "symbol": symbol,
                "strategy": strategy,
                "allowed_strategies": allowed,
                "tier": tier,
                "status": "open",
                "baseline_id": None,
                "created": now_ms(),
                "budget": budget,
                "config": config,
                "snapshot_id": snapshot["snapshot_id"],
                "snapshot": snapshot,
                "label_version": effective_label["label_version"],
                "acceptance_mode": effective_label["acceptance_mode"],
                "rules_version": digest(
                    {"label": effective_label, "code": engine_hash(), "tier": tier}
                ),
                "engine_hash": engine_hash(),
                "strategy_hashes": hashes,
                "runtime_versions": runtime_versions,
                "available_windows": available_windows,
                "window_eligibility": window_eligibility,
            }
            config = await asyncio.to_thread(self.resolve, config, study)
            study["config"] = config
            with self.repository.db:
                self.repository.save_study(study)
                baseline = self.submit(study, config, "desktop", "基线研究", "", "baseline_" + uuid4().hex)
                study["baseline_id"] = baseline["run_id"]
                self.repository.save_study(study)
            self.jobs.launch(baseline, self.spec(study, baseline))
            return self.study(study_id)
        study_id = params.get("study_id")
        study = self.repository.study(identifier(study_id))
        if action == "study.get":
            return self.study(study_id, external=external)
        if action == "grant.create":
            if study["status"] != "open":
                raise ValueError("请先恢复研究再创建授权")
            hours = params.get("expires_hours", 8)
            if type(hours) not in (int, float) or not 0 < hours <= 720:
                raise ValueError("授权时长需大于 0 且不超过 720 小时")
            import secrets

            grant_id, token = "grant_" + uuid4().hex, secrets.token_urlsafe(48)
            expires = now_ms() + int(hours * 3600000)
            path = self.grant_path(grant_id)
            with self.repository.db:
                self.repository.db.execute(
                    "INSERT INTO research_grants VALUES(?,?,?,?,0)",
                    (grant_id, study_id, hashlib.sha256(token.encode()).hexdigest(), expires),
                )
                self.repository.audit(principal, action, study_id, grant_id)
                write_json(
                    path,
                    {
                        "grant_id": grant_id,
                        "token": token,
                        "study_id": study_id,
                        "data_dir": str(self.root),
                        "expires_at": expires,
                    },
                )
                os.chmod(path, 0o600)
            return {"grant_id": grant_id, "path": str(path), "expires_at": expires}
        if action == "grant.revoke":
            grant_id = identifier(params["grant_id"])
            with self.repository.db:
                cursor = self.repository.db.execute(
                    "UPDATE research_grants SET revoked=1 WHERE id=? AND study_id=?", (grant_id, study_id)
                )
                if not cursor.rowcount:
                    raise LookupError("找不到授权")
                self.repository.audit(principal, action, study_id, grant_id)
            self.grant_path(grant_id).unlink(missing_ok=True)
            for run in self.repository.runs(study_id, 1000):
                if run["source"] == grant_id and run["run_id"] in self.jobs.tasks:
                    self.jobs.control(run, "cancel")
            return {"revoked": True}
        if action in {"study.pause", "study.resume", "study.close", "study.cleanup"}:
            if action == "study.cleanup":
                if study["status"] not in {"closed", "cleaned"}:
                    raise ValueError("请先关闭研究再清理产物")
                if any(i["study_id"] == study_id for i in self.jobs.items.values()):
                    raise ValueError("研究任务仍在停止，请稍后重试")
                for run in self.repository.runs(study_id, 100000):
                    await asyncio.to_thread(remove_artifacts, self.jobs.directory(run))
                    run.update(status="cleaned", resumable=False, disk_bytes=0,
                               trials_reserved=0, runtime_reserved=0)
                    self.repository.save_run(run)
                await asyncio.to_thread(remove_artifacts, self.root / "research/studies" / study_id)
                others = self.repository.studies(100000)
                if not any(s["study_id"] != study_id and s["status"] != "cleaned"
                           and s["snapshot_id"] == study["snapshot_id"] for s in others):
                    await asyncio.to_thread(remove_artifacts,
                                            self.root / "research/snapshots" / study["snapshot_id"])
                study["status"] = "cleaned"
            else:
                if study["status"] in {"closed", "cleaned"}:
                    raise ValueError("研究已关闭，不能重新开放")
                study["status"] = {"study.pause": "paused", "study.resume": "open",
                                   "study.close": "closed"}[action]
                for item in list(self.jobs.items.values()):
                    if item["study_id"] != study_id or "evaluation_id" in item:
                        continue
                    if action == "study.close":
                        self.jobs.control(item, "cancel")
                    else:
                        key = item["run_id"]
                        reasons = self.jobs.reasons.setdefault(key, set())
                        if action == "study.pause":
                            reasons.add("study")
                        else:
                            reasons.discard("study")
                        self.jobs.apply_pause(key, item)
                if action == "study.close":
                    grants = self.repository.db.execute(
                        "SELECT id FROM research_grants WHERE study_id=?", (study_id,)).fetchall()
                    self.repository.db.execute(
                        "UPDATE research_grants SET revoked=1 WHERE study_id=?", (study_id,))
                    for row in grants:
                        self.grant_path(row["id"]).unlink(missing_ok=True)
            with self.repository.db:
                self.repository.save_study(study)
                self.repository.audit(principal, action, study_id)
            return self.study(study_id)
        if action == "study.update_budget":
            budget = resolve_budget(params["budget"])
            usage = self.repository.usage(study_id)
            committed = {
                "max_runs": usage["runs"],
                "max_trials": usage["trials"] + usage["trials_reserved"],
                "max_runtime_seconds": usage["runtime_seconds"] + usage["runtime_reserved"],
                "max_disk_bytes": usage["disk_bytes"] + usage["disk_reserved"],
                "max_threads": max((r["config"]["resources"]["threads"]
                                    for r in self.repository.runs(study_id, 100000)
                                    if r["status"] in {"queued", "running", "paused"}), default=1),
            }
            if any(budget[key] < value for key, value in committed.items()):
                raise ValueError("研究预算不能低于已用或已预留额度")
            study["budget"] = budget
            with self.repository.db:
                self.repository.save_study(study)
                self.repository.audit(principal, action, study_id)
            return self.study(study_id)
        if action == "experiment.validate":
            if study["status"] != "open":
                raise ValueError("研究已关闭或暂停")
            raw = params.get("config", params)
            config = await asyncio.to_thread(self.resolve, raw, study)
            reserve(study["budget"], self.repository.usage(study_id), config)
            return {
                "config": config,
                "changes": config_changes(study["config"], config),
                "trials_requested": trial_budget(config),
            }
        if action == "experiment.list":
            offset, limit = pagination(params)
            return {
                "items": [self.public_run(r) for r in self.repository.runs(study_id, limit, offset)],
                "total": self.repository.usage(study_id)["runs"],
            }
        if action == "experiment.submit":
            request_id = identifier(params.get("request_id"))
            raw = params.get("config", params)
            config = await asyncio.to_thread(self.resolve, raw, study)
            hypothesis = params.get("hypothesis", raw.get("hypothesis", ""))
            if not isinstance(hypothesis, str) or len(hypothesis) > 8000:
                raise ValueError("实验假设需为不超过 8000 字的文本")
            parent = params.get("parent_run_id", raw.get("parent_run_id", study["baseline_id"]))
            if parent:
                self.repository.run(study_id, identifier(parent))
            fingerprint = digest(
                {
                    "action": action,
                    "study": study_id,
                    "config": config,
                    "hypothesis": hypothesis,
                    "parent": parent,
                }
            )
            previous = self.repository.previous(principal, request_id, fingerprint)
            if previous is not None:
                return previous
            with self.repository.db:
                run = self.submit(study, config, principal, hypothesis, parent, "run_" + uuid4().hex)
                response = self.public_run(run)
                self.repository.remember(principal, request_id, fingerprint, response)
                self.repository.audit(principal, action, study_id, run["run_id"])
            self.jobs.launch(run, self.spec(study, run))
            return response
        if action == "experiment.compare":
            baseline = await self.read_report(study, params.get("baseline_id", study["baseline_id"]))
            candidate = await self.read_report(study, params["candidate_id"])
            return await asyncio.to_thread(compare_reports, baseline, candidate, tier=study["tier"])
        if action == "recommendation.submit":
            candidate_id = params["candidate_id"]
            baseline = await self.read_report(study, study["baseline_id"])
            candidate = await self.read_report(study, candidate_id)
            compared = await asyncio.to_thread(compare_reports, baseline, candidate, tier=study["tier"])
            if not compared["comparable"]:
                raise ValueError(compared["reason"])
            summary, risks = params.get("summary", ""), params.get("risks", [])
            if not isinstance(summary, str) or len(summary) > 8000 or len(encode(risks)) > 16000:
                raise ValueError("候选说明或风险过长")
            request_id = identifier(params.get("request_id"))
            fingerprint = digest(
                {
                    "action": action,
                    "study": study_id,
                    "candidate": candidate_id,
                    "summary": summary,
                    "risks": risks,
                }
            )
            previous = self.repository.previous(principal, request_id, fingerprint)
            if previous is not None:
                return previous
            item = {
                "recommendation_id": "rec_" + uuid4().hex,
                "study_id": study_id,
                "candidate_id": candidate_id,
                "summary": summary,
                "risks": risks,
                "changes": compared["changes"],
                "degraded_sides": compared["degraded_sides"],
                "baseline_id": study["baseline_id"],
                "created": now_ms(),
            }
            with self.repository.db:
                self.repository.db.execute(
                    "INSERT INTO recommendations VALUES(?,?,?,?)",
                    (item["recommendation_id"], study_id, item["created"], encode(item)),
                )
                self.repository.remember(principal, request_id, fingerprint, item)
                self.repository.audit(principal, action, study_id, item["recommendation_id"])
            return item
        if action.startswith("evaluation."):
            if study["status"] in {"closed", "cleaned"}:
                raise ValueError("研究已关闭")
            return await self.evaluation(action, study, params)
        run = self.repository.run(study_id, identifier(params.get("run_id")))
        if action == "experiment.get":
            return self.public_run(run)
        if action == "experiment.report":
            offset, limit = pagination(params)
            report = await self.read_report(study, run["run_id"])
            return await asyncio.to_thread(project_report, report, run["config"], offset=offset, limit=limit)
        if action == "experiment.trials":
            offset, limit = pagination(params)
            return await asyncio.to_thread(self.trials, run, offset, limit)
        if action in {"experiment.pause", "experiment.resume", "experiment.cancel"}:
            if action == "experiment.resume" and study["status"] != "open":
                raise ValueError("研究已关闭或暂停")
            if external and run["source"] != principal:
                raise Forbidden("只能控制该授权创建的实验")
            if run["status"] == "completed":
                raise ValueError("实验已经完成")
            if action == "experiment.resume" and run["run_id"] not in self.jobs.tasks:
                if engine_hash() != study["engine_hash"]:
                    raise ValueError("引擎内容已变化，不能继续旧实验")
                spec = self.spec(study, run)
                saved = json.loads((self.jobs.directory(run) / "request.json").read_text(encoding="utf-8"))
                if digest(saved) != digest(spec) or digest(run["config"]) != run["config_hash"]:
                    raise ValueError("实验输入或依赖已变化，不能恢复原断点")
                if principal != "desktop":
                    self.jobs.check_grant(spec)
                with self.repository.db:
                    usage = self.repository.usage(study_id)
                    trials, seconds = reserve(
                        study["budget"], usage, run["config"], resume=True, existing=run
                    )
                    run.update(
                        status="queued",
                        trials_reserved=trials,
                        runtime_reserved=seconds,
                        message="等待恢复",
                        resumable=False,
                    )
                    self.repository.save_run(run)
                self.jobs.launch(run, spec, desktop_resume=not external)
            else:
                self.jobs.control(run, action.split(".")[1])
            with self.repository.db:
                self.repository.audit(principal, action, study_id, run["run_id"])
            return self.public_run(self.repository.run(study_id, run["run_id"]))
        raise ValueError("未知的研究命令")

    def public_run(self, run):
        result = {key: value for key, value in run.items() if key not in {"strategy_hash", "principal"}}
        if result.get("status") in {"failed", "interrupted"}:
            result["message"] = "实验已停止，断点已保留，请在桌面检查原因"
        return result

    def submit(self, study, config, principal, hypothesis, parent, run_id):
        if study["status"] != "open":
            raise ValueError("研究已关闭或暂停")
        if engine_hash() != study["engine_hash"]:
            raise ValueError("引擎内容已变化，请创建新研究")
        trials, seconds = reserve(study["budget"], self.repository.usage(study["study_id"]), config)
        if shutil.disk_usage(self.root).free < config["resources"]["max_disk_bytes"]:
            raise QuotaExceeded("本机可用磁盘空间不足")
        run = {
            "run_id": run_id,
            "study_id": study["study_id"],
            "symbol": study["symbol"],
            "created": now_ms(),
            "status": "queued",
            "progress": 0,
            "message": "等待训练资源",
            "source": principal,
            "hypothesis": hypothesis,
            "parent_run_id": parent,
            "config": config,
            "config_hash": digest(config),
            "resumable": False,
            "trials_reserved": trials,
            "runtime_reserved": seconds,
            "trials_used": 0,
            "runtime_seconds": 0,
            "disk_bytes": 0,
        }
        directory = self.jobs.directory(run)
        directory.mkdir(parents=True)
        self.stage_strategy(study, run, directory)
        write_json(directory / "config.json", config)
        self.repository.save_run(run)
        return run

    async def read_report(self, study, run_id):
        run = self.repository.run(study["study_id"], identifier(run_id))
        if run["status"] != "completed":
            raise ValueError("实验尚未完整结束，无法进行完整比较")
        path = self.jobs.directory(run) / "research-report.json"
        report = await asyncio.to_thread(lambda: json.loads(path.read_text(encoding="utf-8")))
        if run.get("report_hash") and digest(report) != run["report_hash"]:
            raise ValueError("研究报告内容已变化，不能比较或验收")
        report.update(
            config=run["config"],
            snapshot_id=study["snapshot_id"],
            symbol=study["symbol"],
            label_version=study["label_version"],
            acceptance_mode=study["acceptance_mode"],
            tier=study["tier"],
            rules_version=study["rules_version"],
            resource_usage={
                "actual_threads": run.get("actual_threads"),
                "runtime_seconds": run.get("runtime_seconds"),
                "disk_bytes": run.get("disk_bytes"),
                "trials_used": run.get("trials_used"),
            },
        )
        return report

    def trials(self, run, offset, limit):
        from contextlib import closing

        path = self.jobs.directory(run) / "optuna.sqlite3"
        if not path.is_file():
            return {"items": [], "total": 0}
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            total = db.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
            items = []
            for row in db.execute(
                "SELECT trial_id,number,state FROM trials ORDER BY trial_id LIMIT ? OFFSET ?", (limit, offset)
            ):
                trial = dict(row)
                trial["params"] = dict(
                    db.execute(
                        "SELECT param_name,param_value FROM trial_params WHERE trial_id=?", (row["trial_id"],)
                    )
                )
                values = db.execute(
                    "SELECT value FROM trial_values WHERE trial_id=?", (row["trial_id"],)
                ).fetchall()
                trial["values"] = [r[0] for r in values]
                items.append(trial)
            return {"items": items, "total": total}

    async def evaluation(self, action, study, params):
        request_id = identifier(params.get("request_id"))
        run = self.repository.run(study["study_id"], identifier(params.get("run_id")))
        if run["status"] != "completed":
            raise ValueError("只能冻结已完成的研究实验")
        if engine_hash() != study["engine_hash"]:
            raise ValueError("引擎内容已变化，请在相同环境中验收")
        fingerprint = digest({"action": action, "study": study["study_id"], "run": run["run_id"],
                              "evaluation_id": params.get("evaluation_id") if action == "evaluation.resume" else None})
        previous = self.repository.previous("desktop", request_id, fingerprint)
        if previous is not None:
            return next(
                (
                    e
                    for e in self.repository.evaluations(study["study_id"])
                    if e["evaluation_id"] == previous["evaluation_id"]
                ),
                previous,
            )
        if action == "evaluation.resume":
            evaluation_id = identifier(params.get("evaluation_id"))
            item = next(
                (
                    e
                    for e in self.repository.evaluations(study["study_id"])
                    if e["evaluation_id"] == evaluation_id and e["run_id"] == run["run_id"]
                ),
                None,
            )
            if not item or item["status"] not in {"failed", "interrupted"}:
                raise ValueError("没有可恢复的冻结验收")
            report = await self.read_report(study, run["run_id"])
            spec = self.spec(study, run, evaluation=True, selection=report["selection"])
            if item["selection_hash"] != digest(report["selection"]):
                raise ValueError("原冻结配置已变更，不能恢复验收")
            self.jobs.launch(item, spec)
            item.update(status="freezing", message="恢复原冻结候选")
            with self.repository.db:
                self.repository.save_evaluation(item)
                self.repository.remember("desktop", request_id, fingerprint, item)
                self.repository.audit("desktop", action, study["study_id"], evaluation_id)
            return item
        if action != "evaluation.start":
            raise ValueError("未知验收动作")
        report = await self.read_report(study, run["run_id"])
        info = holdout_summary(
            self.repository.db,
            study["symbol"],
            millis(study["snapshot"]["sealed_start"]),
            millis(study["snapshot"]["end_exclusive"]),
        )
        reused = info["status"] != "unused"
        evaluation_id = "eval_" + uuid4().hex
        item = {
            "evaluation_id": evaluation_id,
            "study_id": study["study_id"],
            "run_id": run["run_id"],
            "symbol": study["symbol"],
            "config": run["config"],
            "created": now_ms(),
            "status": "freezing",
            "diagnostic": reused,
            "overlap_count": info["count"],
            "overlap_sources": info["sources"],
            "progress": 0,
            "message": (
                f"正在冻结候选并验收（同区间历史已评估 {info['count']} 次，将标记为探索性并登记入模型列表）"
                if reused
                else "正在冻结候选并验收"
            ),
            "start_ms": millis(study["snapshot"]["sealed_start"]),
            "end_ms": millis(study["snapshot"]["end_exclusive"]),
            "selection_hash": digest(report["selection"]),
            "holdout_used": False,
        }
        directory = self.jobs.directory(item)
        directory.mkdir(parents=True)
        self.stage_strategy(study, run, directory)
        write_json(directory / "config.json", run["config"])
        with self.repository.db:
            self.repository.save_evaluation(item)
            self.repository.remember("desktop", request_id, fingerprint, item)
            self.repository.audit("desktop", action, study["study_id"], evaluation_id)
        self.jobs.launch(item, self.spec(study, run, evaluation=True, selection=report["selection"]))
        return item

    async def freezing(self, item, directory):
        frozen_hash = await asyncio.to_thread(model_digest, directory)
        if item.get("model_hash") and item["model_hash"] != frozen_hash:
            raise ValueError("冻结候选模型已变化，不能恢复原验收")
        info = holdout_summary(
            self.repository.db,
            item["symbol"],
            item["start_ms"],
            item["end_ms"],
            exclude=item["evaluation_id"],
        )
        item.update(
            status="evaluating",
            holdout_used=True,
            model_hash=frozen_hash,
            diagnostic=item["diagnostic"] or info["status"] != "unused",
            overlap_count=max(int(item.get("overlap_count", 0) or 0), info["count"]),
            overlap_sources=info["sources"] or list(item.get("overlap_sources") or []),
        )
        self.jobs.save(item)

    async def evaluated(self, item, report, directory):
        from .model_packages import validate_model_inference

        manifest = await asyncio.to_thread(validate_model_inference, directory)
        item["metrics"] = report.get("metrics", {})
        item["report_hash"] = digest(report)
        if item.get("holdout_used") and model_digest(directory) != item.get("model_hash"):
            raise ValueError("验收结束时冻结模型内容不一致")
        if not any(s.get("status") == "trained" for s in manifest["sides"].values()):
            item.update(status="completed", progress=100, message="样本不足，没有可登记的训练方向")
            return
        if not item.get("holdout_used"):
            raise ValueError("缺少封存使用记录，无法登记本次验收")
        overlap_count = int(item.get("overlap_count", 0) or 0)
        item.update(
            status="completed",
            progress=100,
            message=(
                f"验收完成，已登记到模型列表（同区间历史第 {overlap_count + 1} 次评估，属探索性回测，请以新行情前瞻观察）"
                if item["diagnostic"]
                else "最终验收完成，已登记到模型列表，请审核方向与档位"
            ),
        )
        version = directory.name
        target = self.root / "models" / version
        staging = target.with_name("." + version + ".tmp")
        if target.exists():
            await asyncio.to_thread(validate_model_inference, target)
            if model_digest(target) != item["model_hash"]:
                raise ValueError("已发布的候选模型内容不匹配")
        else:
            staging.parent.mkdir(parents=True, exist_ok=True)
            if staging.exists():
                await asyncio.to_thread(shutil.rmtree, staging)
            await asyncio.to_thread(
                shutil.copytree,
                directory,
                staging,
                ignore=shutil.ignore_patterns(
                    "train.log", "optuna*", "checkpoint*", "request.json", "sealed-permit.json"
                ),
            )
            await asyncio.to_thread(validate_model_inference, staging)
            staging.rename(target)
        with self.app.store.db:
            if self.app.store.get_model_by_version(version) is None:
                self.app.store.add_model(
                    item["symbol"],
                    item["config"]["strategy"],
                    version,
                    now_ms(),
                    report,
                    record_holdout=False,
                )
        item["version"] = version
        self.app.mark("models")
