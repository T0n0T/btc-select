"""Study budgets and reservations, with no process or UI dependencies."""

DEFAULT_BUDGET = {
    "max_runs": 9,
    "max_trials": 100,
    "max_threads": 2,
    "max_runtime_seconds": 14400,
    "max_disk_bytes": 2_000_000_000,
}
LIMITS = {
    "max_runs": (1, 1000),
    "max_trials": (0, 100000),
    "max_threads": (1, 256),
    "max_runtime_seconds": (1, 604800),
    "max_disk_bytes": (1_000_000, 100_000_000_000),
}


class QuotaExceeded(ValueError):
    pass


def resolve_budget(raw):
    if not isinstance(raw, dict) or raw.keys() - DEFAULT_BUDGET.keys():
        raise ValueError("无效的研究预算字段")
    budget = {**DEFAULT_BUDGET, **raw}
    for key, value in budget.items():
        low, high = LIMITS[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} 必须是 {low} 至 {high} 的整数")
    return budget


def trial_budget(config):
    search = config["search"]
    total = search["strategy_trials"] if any(isinstance(v, dict) for v in config["strategy_params"].values()) else 0
    return total + sum(search["xgb_trials"][side] for side in ("B", "S")
                       if any(isinstance(v, dict) for v in config["xgb"][side].values()))


def reserve(budget, usage, config, *, resume=False, existing=None):
    trials = trial_budget(config)
    resources = config["resources"]
    existing = existing or {}
    remaining_trials = max(0, trials - existing.get("trials_used", 0))
    remaining_seconds = max(0, resources["max_runtime_seconds"] - existing.get("runtime_seconds", 0))
    remaining_disk = max(0, resources["max_disk_bytes"] - existing.get("disk_bytes", 0))
    if resume and remaining_seconds <= 0:
        raise QuotaExceeded("该实验运行时间已用尽，请复制配置创建新实验")
    checks = [
        (not resume and usage["runs"] >= budget["max_runs"], "实验次数额度已耗尽"),
        (
            remaining_trials + usage["trials"] + usage["trials_reserved"] > budget["max_trials"],
            "搜索试验额度不足",
        ),
        (resources["threads"] > budget["max_threads"], "申请线程超过研究授权"),
        (
            remaining_seconds + usage["runtime_seconds"] + usage["runtime_reserved"]
            > budget["max_runtime_seconds"],
            "累计运行时间额度不足",
        ),
        (
            remaining_disk + usage["disk_bytes"] + usage.get("disk_reserved", 0) > budget["max_disk_bytes"],
            "研究磁盘额度不足",
        ),
    ]
    for failed, message in checks:
        if failed:
            raise QuotaExceeded(message)
    return trials, resources["max_runtime_seconds"]
