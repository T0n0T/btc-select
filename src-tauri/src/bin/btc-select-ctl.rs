//! Stable JSON CLI for the BTC Select restricted local control endpoint.
//!
//! Only transport, grant-file loading and structural argument mapping live
//! here. Python rechecks expiry, authorization scope, budgets and allowed methods.
#[path = "../protocol.rs"]
#[allow(dead_code)]
mod protocol;
#[path = "../runtime.rs"]
#[allow(dead_code)]
mod runtime;

use protocol::codes;
use serde_json::{json, Map, Value};
use std::{
    env, fs,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const DISCOVERY_MAX_BYTES: u64 = 16 * 1024;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

const USAGE: &str = "\
用法: btc-select-ctl <命令> [选项]

命令:
  capabilities
  study get [研究ID]
  experiment validate --file <config.json>
  experiment submit --file <config.json> [--request-id <id>]
  experiment list [--study <研究ID>] [--limit N] [--offset N]
  experiment get|report|trials|pause|resume|cancel <run_id> [--limit N] [--offset N]
  experiment compare --baseline <run_id> --candidate <run_id>
  recommendation submit --file <recommendation.json>
  indicator import --file <indicator.json> [--no-activate]
  indicator list
  indicator activate <指标ID或标题>
  indicator deactivate
  indicator remove <指标ID或标题>
  indicator export <指标ID或标题> --out <file.json> [--force]

通用选项:
  --grant <授权文件>       也可通过环境变量 BTC_SELECT_GRANT 指定
  --request-id <id>        幂等请求编号
  --out <文件>             indicator export 的输出路径
  --force                  indicator export 覆盖已存在文件
  --json                   始终输出稳定 JSON（兼容保留）
  --help, --version
";

struct CliEnv {
    grant_env: Option<String>,
    runtime_root: Option<PathBuf>,
    timeout: Duration,
}

impl CliEnv {
    fn from_process() -> Self {
        Self {
            grant_env: env::var("BTC_SELECT_GRANT")
                .ok()
                .filter(|value| !value.is_empty()),
            runtime_root: None,
            timeout: DEFAULT_TIMEOUT,
        }
    }
}

#[derive(Debug)]
struct CliError {
    code: &'static str,
    message: String,
}

impl CliError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

#[derive(Default)]
struct ParsedArgs {
    json: bool,
    grant: Option<String>,
    request_id: Option<String>,
    file: Option<String>,
    study: Option<String>,
    limit: Option<u64>,
    offset: Option<u64>,
    run_id: Option<String>,
    baseline: Option<String>,
    candidate: Option<String>,
    activate: Option<bool>,
    out: Option<String>,
    force: bool,
    positional: Vec<String>,
}

fn parse_u64_flag(name: &str, value: &str) -> Result<u64, CliError> {
    value
        .parse::<u64>()
        .map_err(|_| CliError::new(codes::INVALID_REQUEST, format!("{name} 必须是非负整数")))
}

fn parse_args(args: &[String]) -> Result<ParsedArgs, CliError> {
    let mut parsed = ParsedArgs::default();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        index += 1;
        if arg == "--json" {
            parsed.json = true;
            continue;
        }
        if arg.starts_with('-') {
            let (name, inline) = match arg.split_once('=') {
                Some((name, value)) => (name, Some(value.to_owned())),
                None => (arg.as_str(), None),
            };
            let mut take_value = |label: &str| -> Result<String, CliError> {
                if let Some(value) = inline.clone() {
                    if value.is_empty() {
                        return Err(CliError::new(
                            codes::INVALID_REQUEST,
                            format!("{label} 缺少参数值"),
                        ));
                    }
                    return Ok(value);
                }
                if index >= args.len() {
                    return Err(CliError::new(
                        codes::INVALID_REQUEST,
                        format!("{label} 缺少参数值"),
                    ));
                }
                let value = args[index].clone();
                index += 1;
                Ok(value)
            };
            match name {
                "--grant" => parsed.grant = Some(take_value("--grant")?),
                "--request-id" => parsed.request_id = Some(take_value("--request-id")?),
                "--file" => parsed.file = Some(take_value("--file")?),
                "--study" | "--study-id" => parsed.study = Some(take_value("--study")?),
                "--limit" => {
                    let value = take_value("--limit")?;
                    parsed.limit = Some(parse_u64_flag("--limit", &value)?);
                }
                "--offset" => {
                    let value = take_value("--offset")?;
                    parsed.offset = Some(parse_u64_flag("--offset", &value)?);
                }
                "--run-id" | "--id" => parsed.run_id = Some(take_value("--run-id")?),
                "--baseline" => parsed.baseline = Some(take_value("--baseline")?),
                "--candidate" => parsed.candidate = Some(take_value("--candidate")?),
                "--activate" => parsed.activate = Some(true),
                "--no-activate" => parsed.activate = Some(false),
                "--out" => parsed.out = Some(take_value("--out")?),
                "--force" => parsed.force = true,
                other => {
                    return Err(CliError::new(
                        codes::INVALID_REQUEST,
                        format!("未知选项 {other}"),
                    ))
                }
            }
            continue;
        }
        parsed.positional.push(arg.clone());
    }
    Ok(parsed)
}

fn check_flags(parsed: &ParsedArgs, allowed: &[&str]) -> Result<(), CliError> {
    let presence = [
        ("file", parsed.file.is_some()),
        ("study", parsed.study.is_some()),
        ("limit", parsed.limit.is_some()),
        ("offset", parsed.offset.is_some()),
        ("run-id", parsed.run_id.is_some()),
        ("baseline", parsed.baseline.is_some()),
        ("candidate", parsed.candidate.is_some()),
        ("activate", parsed.activate.is_some()),
        ("out", parsed.out.is_some()),
        ("force", parsed.force),
    ];
    for (name, present) in presence {
        if present && !allowed.contains(&name) {
            return Err(CliError::new(
                codes::INVALID_REQUEST,
                format!("当前命令不支持 --{name}"),
            ));
        }
    }
    Ok(())
}

fn unique_positional(mut rest: Vec<String>, label: &str) -> Result<Option<String>, CliError> {
    if rest.len() > 1 {
        return Err(CliError::new(
            codes::INVALID_REQUEST,
            format!("{label} 只能提供一个值"),
        ));
    }
    Ok(rest.pop())
}

fn read_json_file(path: &str, label: &str) -> Result<Map<String, Value>, CliError> {
    let metadata = fs::metadata(path)
        .map_err(|_| CliError::new(codes::INVALID_CONFIG, format!("无法读取{label}：{path}")))?;
    if !metadata.is_file() {
        return Err(CliError::new(
            codes::INVALID_CONFIG,
            format!("{label}必须是普通文件"),
        ));
    }
    if metadata.len() > protocol::MAX_GRANT_BYTES as u64 {
        return Err(CliError::new(
            codes::INVALID_CONFIG,
            format!("{label}超过大小上限"),
        ));
    }
    let bytes = fs::read(path)
        .map_err(|_| CliError::new(codes::INVALID_CONFIG, format!("无法读取{label}：{path}")))?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|_| CliError::new(codes::INVALID_CONFIG, format!("{label}不是有效的 JSON")))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(CliError::new(
            codes::INVALID_CONFIG,
            format!("{label}必须是 JSON 对象"),
        )),
    }
}

fn fill_study_id(params: &mut Map<String, Value>, study_id: &str) {
    let missing = params
        .get("study_id")
        .map(|value| value.is_null())
        .unwrap_or(true);
    if missing {
        params.insert("study_id".into(), Value::String(study_id.into()));
    }
}

#[derive(Debug)]
struct IndicatorExportTarget {
    path: PathBuf,
    force: bool,
}

fn resolve_command(
    parsed: ParsedArgs,
    grant: &protocol::Grant,
) -> Result<(String, Value, Option<IndicatorExportTarget>), CliError> {
    let mut positionals = parsed.positional.clone();
    if positionals.is_empty() {
        return Err(CliError::new(codes::INVALID_REQUEST, "缺少命令"));
    }
    let (method, rest) = if positionals[0] == "capabilities" {
        positionals.remove(0);
        ("capabilities".to_owned(), positionals)
    } else if positionals[0].contains('.') {
        let candidate = positionals.remove(0);
        if !protocol::is_allowed_method(&candidate) {
            return Err(CliError::new(codes::FORBIDDEN, "请求的方法不在允许列表内"));
        }
        (candidate, positionals)
    } else {
        if positionals.len() < 2 {
            return Err(CliError::new(codes::INVALID_REQUEST, "缺少子命令"));
        }
        let group = positionals.remove(0);
        let action = positionals.remove(0);
        let method = match (group.as_str(), action.as_str()) {
            ("study", "get") => "study.get",
            ("experiment", "validate") => "experiment.validate",
            ("experiment", "submit") => "experiment.submit",
            ("experiment", "list") => "experiment.list",
            ("experiment", "get") => "experiment.get",
            ("experiment", "report") => "experiment.report",
            ("experiment", "trials") => "experiment.trials",
            ("experiment", "pause") => "experiment.pause",
            ("experiment", "resume") => "experiment.resume",
            ("experiment", "cancel") => "experiment.cancel",
            ("experiment", "compare") => "experiment.compare",
            ("recommendation", "submit") => "recommendation.submit",
            ("indicator", "import") => "indicator.import",
            ("indicator", "list") => "indicator.list",
            ("indicator", "activate") => "indicator.activate",
            ("indicator", "deactivate") => "indicator.deactivate",
            ("indicator", "remove") => "indicator.remove",
            ("indicator", "export") => "indicator.export",
            _ => return Err(CliError::new(codes::INVALID_REQUEST, "未知命令")),
        }
        .to_owned();
        (method, positionals)
    };

    let params = match method.as_str() {
        "capabilities" => {
            check_flags(&parsed, &[])?;
            if let Some(extra) = unique_positional(rest, "capabilities")? {
                return Err(CliError::new(
                    codes::INVALID_REQUEST,
                    format!("capabilities 不接受参数 {extra}"),
                ));
            }
            json!({})
        }
        "study.get" => {
            check_flags(&parsed, &["study"])?;
            let positional = unique_positional(rest, "study.get")?;
            let study_id = positional
                .or(parsed.study.clone())
                .unwrap_or_else(|| grant.study_id.clone());
            if !protocol::is_valid_text_field(&study_id, 256) {
                return Err(CliError::new(codes::INVALID_REQUEST, "研究 ID 格式无效"));
            }
            json!({"study_id": study_id})
        }
        "experiment.validate" | "experiment.submit" | "recommendation.submit" => {
            check_flags(&parsed, &["file"])?;
            if let Some(extra) = unique_positional(rest, &method)? {
                return Err(CliError::new(
                    codes::INVALID_REQUEST,
                    format!("{method} 不接受位置参数 {extra}"),
                ));
            }
            let file = parsed
                .file
                .as_deref()
                .ok_or_else(|| CliError::new(codes::INVALID_REQUEST, "缺少 --file 参数"))?;
            let mut params = read_json_file(file, "配置文件")?;
            fill_study_id(&mut params, &grant.study_id);
            Value::Object(params)
        }
        "experiment.list" => {
            check_flags(&parsed, &["study", "limit", "offset"])?;
            if let Some(extra) = unique_positional(rest, "experiment.list")? {
                return Err(CliError::new(
                    codes::INVALID_REQUEST,
                    format!("experiment list 不接受位置参数 {extra}"),
                ));
            }
            let study_id = parsed
                .study
                .clone()
                .unwrap_or_else(|| grant.study_id.clone());
            let mut params = Map::new();
            params.insert("study_id".into(), Value::String(study_id));
            if let Some(limit) = parsed.limit {
                params.insert("limit".into(), json!(limit));
            }
            if let Some(offset) = parsed.offset {
                params.insert("offset".into(), json!(offset));
            }
            Value::Object(params)
        }
        "experiment.get" | "experiment.pause" | "experiment.resume" | "experiment.cancel" => {
            check_flags(&parsed, &["run-id"])?;
            let positional = unique_positional(rest, &method)?;
            let run_id = match (positional, parsed.run_id.clone()) {
                (Some(id), None) | (None, Some(id)) => id,
                (Some(_), Some(_)) => {
                    return Err(CliError::new(
                        codes::INVALID_REQUEST,
                        "run_id 不能同时通过位置参数和 --run-id 提供",
                    ))
                }
                (None, None) => return Err(CliError::new(codes::INVALID_REQUEST, "缺少 run_id")),
            };
            if !protocol::is_valid_text_field(&run_id, 256) {
                return Err(CliError::new(codes::INVALID_REQUEST, "run_id 格式无效"));
            }
            let mut params = Map::new();
            params.insert("study_id".into(), Value::String(grant.study_id.clone()));
            params.insert("run_id".into(), Value::String(run_id));
            Value::Object(params)
        }
        "experiment.report" | "experiment.trials" => {
            check_flags(&parsed, &["run-id", "limit", "offset"])?;
            let positional = unique_positional(rest, &method)?;
            let run_id = match (positional, parsed.run_id.clone()) {
                (Some(id), None) | (None, Some(id)) => id,
                (Some(_), Some(_)) => {
                    return Err(CliError::new(
                        codes::INVALID_REQUEST,
                        "run_id 不能同时通过位置参数和 --run-id 提供",
                    ))
                }
                (None, None) => return Err(CliError::new(codes::INVALID_REQUEST, "缺少 run_id")),
            };
            if !protocol::is_valid_text_field(&run_id, 256) {
                return Err(CliError::new(codes::INVALID_REQUEST, "run_id 格式无效"));
            }
            let mut params = Map::new();
            params.insert("study_id".into(), Value::String(grant.study_id.clone()));
            params.insert("run_id".into(), Value::String(run_id));
            if let Some(limit) = parsed.limit {
                params.insert("limit".into(), json!(limit));
            }
            if let Some(offset) = parsed.offset {
                params.insert("offset".into(), json!(offset));
            }
            Value::Object(params)
        }
        "experiment.compare" => {
            check_flags(&parsed, &["baseline", "candidate"])?;
            if let Some(extra) = unique_positional(rest, "experiment.compare")? {
                return Err(CliError::new(
                    codes::INVALID_REQUEST,
                    format!("experiment compare 不接受位置参数 {extra}"),
                ));
            }
            let baseline = parsed
                .baseline
                .clone()
                .ok_or_else(|| CliError::new(codes::INVALID_REQUEST, "缺少 --baseline 参数"))?;
            let candidate = parsed
                .candidate
                .clone()
                .ok_or_else(|| CliError::new(codes::INVALID_REQUEST, "缺少 --candidate 参数"))?;
            if !protocol::is_valid_text_field(&baseline, 256)
                || !protocol::is_valid_text_field(&candidate, 256)
            {
                return Err(CliError::new(codes::INVALID_REQUEST, "run_id 格式无效"));
            }
            json!({
                "study_id": grant.study_id,
                "baseline_id": baseline,
                "candidate_id": candidate,
            })
        }
        "indicator.import" => {
            check_flags(&parsed, &["file", "activate"])?;
            if let Some(extra) = unique_positional(rest, &method)? {
                return Err(CliError::new(
                    codes::INVALID_REQUEST,
                    format!("{method} 不接受位置参数 {extra}"),
                ));
            }
            let file = parsed
                .file
                .as_deref()
                .ok_or_else(|| CliError::new(codes::INVALID_REQUEST, "缺少 --file 参数"))?;
            let metadata = fs::metadata(file)
                .map_err(|_| CliError::new(codes::INVALID_CONFIG, "无法读取指标文件"))?;
            if !metadata.is_file() {
                return Err(CliError::new(
                    codes::INVALID_CONFIG,
                    "指标文件必须是普通文件",
                ));
            }
            if metadata.len() > protocol::MAX_INDICATOR_FILE_BYTES as u64 {
                return Err(CliError::new(
                    codes::INVALID_CONFIG,
                    "指标文件超过 128 KB 上限",
                ));
            }
            let canonical = fs::canonicalize(file)
                .map_err(|_| CliError::new(codes::INVALID_CONFIG, "无法解析指标文件路径"))?;
            json!({
                "path": canonical.to_string_lossy(),
                "activate": parsed.activate.unwrap_or(true),
            })
        }
        "indicator.list" | "indicator.deactivate" => {
            check_flags(&parsed, &[])?;
            if let Some(extra) = unique_positional(rest, &method)? {
                return Err(CliError::new(
                    codes::INVALID_REQUEST,
                    format!("{method} 不接受位置参数 {extra}"),
                ));
            }
            json!({})
        }
        "indicator.activate" | "indicator.remove" | "indicator.export" => {
            check_flags(
                &parsed,
                if method == "indicator.export" {
                    &["out", "force"]
                } else {
                    &[]
                },
            )?;
            let selector = unique_positional(rest, &method)?
                .ok_or_else(|| CliError::new(codes::INVALID_REQUEST, "缺少指标 ID 或标题"))?;
            if !protocol::is_valid_text_field(&selector, 512) {
                return Err(CliError::new(
                    codes::INVALID_REQUEST,
                    "指标 ID 或标题格式无效",
                ));
            }
            json!({"selector": selector})
        }
        _ => unreachable!("method was checked against the allow-list"),
    };
    let export_target = if method == "indicator.export" {
        let out = parsed
            .out
            .clone()
            .ok_or_else(|| CliError::new(codes::INVALID_REQUEST, "缺少 --out 参数"))?;
        if out.is_empty() || out.contains('\0') {
            return Err(CliError::new(codes::INVALID_REQUEST, "导出文件路径无效"));
        }
        Some(IndicatorExportTarget {
            path: PathBuf::from(out),
            force: parsed.force,
        })
    } else {
        None
    };
    Ok((method, params, export_target))
}

fn generate_request_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let count = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let seed = format!("{}:{}:{}", std::process::id(), nanos, count);
    let hash = runtime::fnv1a64(seed.as_bytes());
    format!("req-{hash:016x}{count:04x}")
}

fn peek_request_id(args: &[String]) -> Option<String> {
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let value = if let Some(value) = arg.strip_prefix("--request-id=") {
            Some(value.to_owned())
        } else if arg == "--request-id" {
            index += 1;
            args.get(index).cloned()
        } else {
            None
        };
        if let Some(value) = value {
            if protocol::is_valid_request_id(&value) {
                return Some(value);
            }
        }
        index += 1;
    }
    None
}

fn load_grant(parsed: &ParsedArgs, env: &CliEnv) -> Result<protocol::Grant, CliError> {
    let path = parsed
        .grant
        .clone()
        .or_else(|| env.grant_env.clone())
        .ok_or_else(|| {
            CliError::new(
                codes::UNAUTHORIZED,
                "未提供研究授权文件（--grant 或 BTC_SELECT_GRANT）",
            )
        })?;
    let metadata = fs::metadata(&path)
        .map_err(|_| CliError::new(codes::UNAUTHORIZED, "无法读取研究授权文件"))?;
    if !metadata.is_file() || metadata.len() > protocol::MAX_GRANT_BYTES as u64 {
        return Err(CliError::new(codes::UNAUTHORIZED, "研究授权文件无效"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.uid() != runtime::current_uid() {
            return Err(CliError::new(
                codes::UNAUTHORIZED,
                "研究授权文件不属于当前用户",
            ));
        }
    }
    let bytes =
        fs::read(&path).map_err(|_| CliError::new(codes::UNAUTHORIZED, "无法读取研究授权文件"))?;
    protocol::parse_grant(&bytes).map_err(|message| CliError::new(codes::UNAUTHORIZED, message))
}

fn is_indicator_command(parsed: &ParsedArgs) -> bool {
    parsed
        .positional
        .first()
        .is_some_and(|first| first == "indicator" || first.starts_with("indicator."))
}

fn read_indicator_grant(path: &str) -> Result<protocol::Grant, CliError> {
    let metadata = fs::metadata(path)
        .map_err(|_| CliError::new(codes::UNAUTHORIZED, "无法读取指标授权文件"))?;
    if !metadata.is_file() || metadata.len() > protocol::MAX_GRANT_BYTES as u64 {
        return Err(CliError::new(codes::UNAUTHORIZED, "指标授权文件无效"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.uid() != runtime::current_uid() {
            return Err(CliError::new(
                codes::UNAUTHORIZED,
                "指标授权文件不属于当前用户",
            ));
        }
    }
    let bytes =
        fs::read(path).map_err(|_| CliError::new(codes::UNAUTHORIZED, "无法读取指标授权文件"))?;
    let grant = protocol::parse_grant(&bytes)
        .map_err(|message| CliError::new(codes::UNAUTHORIZED, message))?;
    if grant.grant_id != protocol::INDICATOR_GRANT_ID {
        return Err(CliError::new(
            codes::UNAUTHORIZED,
            "该文件不是独立的指标授权",
        ));
    }
    Ok(grant)
}

fn load_indicator_grant(parsed: &ParsedArgs, env: &CliEnv) -> Result<protocol::Grant, CliError> {
    if let Some(path) = parsed.grant.as_deref() {
        return read_indicator_grant(path);
    }
    if let Some(path) = env.grant_env.as_deref() {
        if let Ok(grant) = read_indicator_grant(path) {
            return Ok(grant);
        }
    }
    let data_dir = runtime::resolve_default_data_dir()
        .map_err(|message| CliError::new(codes::NOT_RUNNING, message))?;
    let path = runtime::indicator_grant_path(&data_dir);
    read_indicator_grant(&path.to_string_lossy()).map_err(|_| {
        CliError::new(
            codes::UNAUTHORIZED,
            "未找到指标授权，请先启动新版 BTC Select 后重试",
        )
    })
}

fn read_discovery(path: &Path, expected: &runtime::EndpointPaths) -> Result<Value, CliError> {
    let not_running = |message: &str| CliError::new(codes::NOT_RUNNING, message);
    let metadata = fs::symlink_metadata(path)
        .map_err(|_| not_running("BTC Select 桌面未运行或本机接入未开启"))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(not_running("本机接入发现文件无效"));
    }
    if metadata.len() > DISCOVERY_MAX_BYTES {
        return Err(not_running("本机接入发现文件无效"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.uid() != runtime::current_uid() {
            return Err(not_running("本机接入发现文件不属于当前用户"));
        }
    }
    let bytes = fs::read(path).map_err(|_| not_running("无法读取本机接入发现文件"))?;
    let value: Value =
        serde_json::from_slice(&bytes).map_err(|_| not_running("本机接入发现文件无效"))?;
    let object = value
        .as_object()
        .ok_or_else(|| not_running("本机接入发现文件无效"))?;
    if object.get("protocol_version").and_then(Value::as_u64) != Some(protocol::PROTOCOL_VERSION) {
        return Err(not_running("本机接入协议版本不兼容"));
    }
    let data_dir = object
        .get("data_dir")
        .and_then(Value::as_str)
        .ok_or_else(|| not_running("本机接入发现文件无效"))?;
    if runtime::canonical_data_dir(Path::new(data_dir)) != expected.data_dir {
        return Err(not_running("端点与授权数据目录不匹配"));
    }
    let endpoint = object
        .get("endpoint")
        .and_then(Value::as_str)
        .ok_or_else(|| not_running("本机接入发现文件无效"))?;
    if object.get("transport").and_then(Value::as_str) != Some(expected.transport) {
        return Err(not_running("端点与授权数据目录不匹配"));
    }
    #[cfg(unix)]
    if endpoint != expected.address {
        return Err(not_running("端点与授权数据目录不匹配"));
    }
    #[cfg(windows)]
    if !endpoint.starts_with(r"\\.\pipe\btc-select-")
        || endpoint.len() > 256
        || !endpoint.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'\\' | b'.' | b'_' | b'-' | b'|')
        })
    {
        return Err(not_running("端点与授权数据目录不匹配"));
    }
    let instance_id = object
        .get("instance_id")
        .and_then(Value::as_str)
        .filter(|value| protocol::is_valid_text_field(value, protocol::MAX_ID_CHARS * 2))
        .ok_or_else(|| not_running("本机接入发现文件无效"))?;
    let _ = instance_id;
    if object.get("listening").and_then(Value::as_bool) != Some(true) {
        return Err(not_running("BTC Select 本机接入未开启"));
    }
    Ok(value)
}

fn read_response_line<R: BufRead>(reader: &mut R, max: usize) -> Result<Vec<u8>, CliError> {
    let mut line = Vec::new();
    loop {
        let buffer = reader.fill_buf().map_err(|error| {
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) {
                CliError::new(codes::TIMEOUT, "等待引擎响应超时")
            } else {
                CliError::new(codes::ENGINE_UNAVAILABLE, "本机接入连接已断开")
            }
        })?;
        if buffer.is_empty() {
            return Err(CliError::new(
                codes::ENGINE_UNAVAILABLE,
                "本机接入连接已断开",
            ));
        }
        if let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
            if line.len() + position > max {
                return Err(CliError::new(
                    codes::ENGINE_UNAVAILABLE,
                    "引擎响应超过大小上限",
                ));
            }
            line.extend_from_slice(&buffer[..position]);
            reader.consume(position + 1);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(line);
        }
        let available = buffer.len();
        if line.len() + available > max {
            return Err(CliError::new(
                codes::ENGINE_UNAVAILABLE,
                "引擎响应超过大小上限",
            ));
        }
        line.extend_from_slice(buffer);
        reader.consume(available);
    }
}

fn run_request(
    parsed: ParsedArgs,
    request_id: &str,
    env: &CliEnv,
    out: &mut dyn Write,
) -> Result<Value, CliError> {
    let grant = if is_indicator_command(&parsed) {
        load_indicator_grant(&parsed, env)?
    } else {
        load_grant(&parsed, env)?
    };
    let (method, params, export_target) = resolve_command(parsed, &grant)?;
    let paths = runtime::endpoint_paths(&grant.data_dir_path(), env.runtime_root.as_deref())
        .map_err(|message| CliError::new(codes::NOT_RUNNING, message))?;
    runtime::verify_existing_runtime_dir(&paths)
        .map_err(|_| CliError::new(codes::NOT_RUNNING, "BTC Select 本机接入未开启"))?;
    let discovery = read_discovery(&paths.endpoint_file, &paths)?;
    let endpoint = discovery["endpoint"]
        .as_str()
        .unwrap_or(&paths.address)
        .to_owned();

    let request = json!({
        "protocol_version": protocol::PROTOCOL_VERSION,
        "grant_id": grant.grant_id,
        "token": grant.token,
        "method": method,
        "request_id": request_id,
        "params": params,
    });
    let mut bytes =
        serde_json::to_vec(&request).map_err(|_| CliError::new(codes::INTERNAL, "无法编码请求"))?;
    if bytes.len() > protocol::DEFAULT_MAX_REQUEST_BYTES {
        return Err(CliError::new(codes::REQUEST_TOO_LARGE, "请求超过大小上限"));
    }
    bytes.push(b'\n');

    let mut connection = runtime::connect_endpoint(&endpoint, env.timeout)
        .map_err(|_| CliError::new(codes::NOT_RUNNING, "本机接入端点不可用"))?;
    connection
        .write_all(&bytes)
        .map_err(|_| CliError::new(codes::ENGINE_UNAVAILABLE, "无法向本机接入端点发送请求"))?;
    connection
        .flush()
        .map_err(|_| CliError::new(codes::ENGINE_UNAVAILABLE, "无法向本机接入端点发送请求"))?;

    let mut reader = BufReader::new(connection);
    let raw = read_response_line(&mut reader, protocol::DEFAULT_MAX_RESPONSE_BYTES)?;
    let mut response: Value = serde_json::from_slice(&raw)
        .map_err(|_| CliError::new(codes::ENGINE_UNAVAILABLE, "本机服务响应无效"))?;
    let object = response
        .as_object_mut()
        .ok_or_else(|| CliError::new(codes::ENGINE_UNAVAILABLE, "本机服务响应无效"))?;
    if object
        .get("request_id")
        .map(Value::is_null)
        .unwrap_or(false)
    {
        object.insert("request_id".into(), Value::String(request_id.to_owned()));
    }
    protocol::validate_business_response(&response, request_id)
        .map_err(|message| CliError::new(codes::ENGINE_UNAVAILABLE, message))?;
    if let Some(target) = export_target {
        if response["ok"].as_bool() == Some(true) {
            write_indicator_export(&mut response, &target)?;
        }
    }
    let _ = out;
    Ok(response)
}

fn write_indicator_export(
    response: &mut Value,
    target: &IndicatorExportTarget,
) -> Result<(), CliError> {
    let result = response.get("result").cloned().unwrap_or(Value::Null);
    let content = result
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| CliError::new(codes::INTERNAL, "指标导出响应缺少内容"))?;
    let id = result.get("id").and_then(Value::as_str).unwrap_or("");
    let title = result.get("title").and_then(Value::as_str).unwrap_or("");
    if !serde_json::from_str::<Value>(content).is_ok_and(|value| value.is_object()) {
        return Err(CliError::new(
            codes::INTERNAL,
            "指标导出内容不是有效的 JSON 对象",
        ));
    }
    if let Ok(metadata) = fs::symlink_metadata(&target.path) {
        if metadata.is_dir() {
            return Err(CliError::new(
                codes::INVALID_CONFIG,
                format!("导出路径是目录：{}", target.path.display()),
            ));
        }
        if !target.force {
            return Err(CliError::new(
                codes::INVALID_CONFIG,
                format!(
                    "导出文件已存在：{}（使用 --force 覆盖）",
                    target.path.display()
                ),
            ));
        }
    }
    let mut bytes = content.as_bytes().to_vec();
    if !bytes.ends_with(b"\n") {
        bytes.push(b'\n');
    }
    fs::write(&target.path, &bytes).map_err(|_| {
        CliError::new(
            codes::INVALID_CONFIG,
            format!("无法写入导出文件：{}", target.path.display()),
        )
    })?;
    let path = std::path::absolute(&target.path)
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|_| target.path.to_string_lossy().into_owned());
    response["result"] = json!({
        "id": id,
        "title": title,
        "path": path,
        "bytes": bytes.len(),
    });
    Ok(())
}

fn write_json_line(out: &mut dyn Write, value: &Value) -> bool {
    let line = match serde_json::to_string(value) {
        Ok(line) => line,
        Err(_) => return false,
    };
    out.write_all(line.as_bytes()).is_ok() && out.write_all(b"\n").is_ok() && out.flush().is_ok()
}

fn emit_failure(
    request_id: Option<&str>,
    error: &CliError,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> i32 {
    let envelope = protocol::error_envelope(request_id, error.code, &error.message);
    if !write_json_line(out, &envelope) {
        return 1;
    }
    let _ = writeln!(err, "btc-select-ctl: {}: {}", error.code, error.message);
    protocol::exit_code_for(error.code)
}

fn execute(args: &[String], env: &CliEnv, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        let _ = out.write_all(USAGE.as_bytes());
        return 0;
    }
    if args.iter().any(|arg| arg == "--version" || arg == "-V") {
        let _ = writeln!(out, "btc-select-ctl {}", env!("CARGO_PKG_VERSION"));
        return 0;
    }
    let fallback_request_id = peek_request_id(args);
    let parsed = match parse_args(args) {
        Ok(parsed) => parsed,
        Err(error) => {
            return emit_failure(fallback_request_id.as_deref(), &error, out, err);
        }
    };
    let request_id = match parsed.request_id.clone() {
        Some(value) => {
            if !protocol::is_valid_request_id(&value) {
                let error = CliError::new(codes::INVALID_REQUEST, "request_id 格式无效");
                return emit_failure(None, &error, out, err);
            }
            value
        }
        None => generate_request_id(),
    };
    let _json_flag = parsed.json;
    match run_request(parsed, &request_id, env, out) {
        Ok(response) => {
            if !write_json_line(out, &response) {
                return 1;
            }
            if response["ok"].as_bool() == Some(true) {
                0
            } else {
                let code = response["error"]["code"]
                    .as_str()
                    .unwrap_or(codes::INTERNAL);
                let message = response["error"]["message"].as_str().unwrap_or("");
                let _ = writeln!(err, "btc-select-ctl: {code}: {message}");
                protocol::exit_code_for(code)
            }
        }
        Err(error) => emit_failure(Some(&request_id), &error, out, err),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let env = CliEnv::from_process();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    let code = execute(&args, &env, &mut out, &mut err);
    std::process::exit(code);
}

#[cfg(test)]
mod command_tests {
    use super::*;

    fn grant() -> protocol::Grant {
        protocol::Grant {
            grant_id: protocol::INDICATOR_GRANT_ID.to_owned(),
            token: "indicator-token".to_owned(),
            study_id: protocol::INDICATOR_STUDY_ID.to_owned(),
            data_dir: std::env::temp_dir().to_string_lossy().into_owned(),
        }
    }

    fn resolve(args: &[&str]) -> (String, Value, Option<IndicatorExportTarget>) {
        let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
        let parsed = parse_args(&args).unwrap();
        resolve_command(parsed, &grant()).unwrap()
    }

    fn resolve_error(args: &[&str]) -> CliError {
        let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
        let parsed = parse_args(&args).unwrap();
        resolve_command(parsed, &grant()).unwrap_err()
    }

    #[test]
    fn maps_indicator_management_commands() {
        let (method, params, target) = resolve(&["indicator", "list"]);
        assert_eq!(method, "indicator.list");
        assert_eq!(params, json!({}));
        assert!(target.is_none());

        let (method, params, target) = resolve(&["indicator", "activate", "倍量K线变色"]);
        assert_eq!(method, "indicator.activate");
        assert_eq!(params, json!({"selector": "倍量K线变色"}));
        assert!(target.is_none());

        let (method, params, target) = resolve(&["indicator", "deactivate"]);
        assert_eq!(method, "indicator.deactivate");
        assert_eq!(params, json!({}));
        assert!(target.is_none());

        let (method, params, target) = resolve(&["indicator", "remove", "btc-imported-demo"]);
        assert_eq!(method, "indicator.remove");
        assert_eq!(params, json!({"selector": "btc-imported-demo"}));
        assert!(target.is_none());

        let (method, params, target) = resolve(&[
            "indicator",
            "export",
            "btc-imported-demo",
            "--out",
            "indicator-export.json",
            "--force",
        ]);
        assert_eq!(method, "indicator.export");
        assert_eq!(params, json!({"selector": "btc-imported-demo"}));
        let target = target.unwrap();
        assert_eq!(target.path, PathBuf::from("indicator-export.json"));
        assert!(target.force);

        let (method, _, _) = resolve(&["indicator.list"]);
        assert_eq!(method, "indicator.list");
    }

    #[test]
    fn validates_indicator_management_options() {
        assert_eq!(
            resolve_error(&["indicator", "list", "--out", "x"]).code,
            codes::INVALID_REQUEST
        );
        assert_eq!(
            resolve_error(&["indicator", "activate"]).code,
            codes::INVALID_REQUEST
        );
        assert_eq!(
            resolve_error(&["indicator", "remove", "",]).code,
            codes::INVALID_REQUEST
        );
        assert_eq!(
            resolve_error(&["indicator", "export", "some-id"]).code,
            codes::INVALID_REQUEST
        );
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{
        os::unix::{
            fs::{DirBuilderExt, PermissionsExt},
            net::UnixListener,
        },
        sync::{
            atomic::{AtomicBool, AtomicUsize},
            Arc, Mutex,
        },
        thread::{self, JoinHandle},
    };

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TestRoot(PathBuf);

    impl TestRoot {
        fn new(tag: &str) -> Self {
            let path = env::temp_dir().join(format!(
                "btc-select-ctl-{tag}-{}-{}",
                std::process::id(),
                TEST_COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    type Responder = dyn Fn(&Value) -> Value + Send + Sync + 'static;

    struct FakeServer {
        paths: runtime::EndpointPaths,
        stop: Arc<AtomicBool>,
        received: Arc<Mutex<Vec<Value>>>,
        thread: Option<JoinHandle<()>>,
    }

    impl FakeServer {
        fn start(
            root: &Path,
            data: &Path,
            responder: impl Fn(&Value) -> Value + Send + Sync + 'static,
        ) -> Self {
            let paths = runtime::endpoint_paths(data, Some(root)).unwrap();
            runtime::ensure_runtime_dir(&paths, Some(root)).unwrap();
            let listener = UnixListener::bind(&paths.address).unwrap();
            listener.set_nonblocking(true).unwrap();
            fs::set_permissions(&paths.address, fs::Permissions::from_mode(0o600)).unwrap();
            let endpoint = json!({
                "protocol_version": 1,
                "instance_id": "test-instance-0001",
                "pid": std::process::id(),
                "data_dir": paths.data_dir.to_string_lossy(),
                "endpoint": paths.address,
                "transport": paths.transport,
                "engine_status": "running",
                "listening": true,
                "updated_at": 0,
            });
            fs::write(&paths.endpoint_file, endpoint.to_string()).unwrap();
            fs::set_permissions(&paths.endpoint_file, fs::Permissions::from_mode(0o600)).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let thread_stop = stop.clone();
            let received = Arc::new(Mutex::new(Vec::new()));
            let thread_received = received.clone();
            let responder: Arc<Responder> = Arc::new(responder);
            let thread = thread::Builder::new()
                .name("fake-control-server".into())
                .spawn(move || {
                    while !thread_stop.load(Ordering::SeqCst) {
                        match listener.accept() {
                            Ok((mut stream, _)) => {
                                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                                let mut reader = BufReader::new(stream.try_clone().unwrap());
                                let mut line = String::new();
                                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                    continue;
                                }
                                let Ok(request) = serde_json::from_str::<Value>(&line) else {
                                    continue;
                                };
                                thread_received.lock().unwrap().push(request.clone());
                                let response = responder(&request);
                                let mut bytes = serde_json::to_vec(&response).unwrap();
                                bytes.push(b'\n');
                                let _ = stream.write_all(&bytes);
                                let _ = stream.flush();
                            }
                            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                                thread::sleep(Duration::from_millis(5));
                            }
                            Err(_) => break,
                        }
                    }
                })
                .unwrap();
            Self {
                paths,
                stop,
                received,
                thread: Some(thread),
            }
        }

        fn requests(&self) -> Vec<Value> {
            self.received.lock().unwrap().clone()
        }
    }

    impl Drop for FakeServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            let _ = fs::remove_file(&self.paths.endpoint_file);
            let _ = fs::remove_file(&self.paths.address);
        }
    }

    fn echo_responder(request: &Value) -> Value {
        json!({
            "protocol_version": 1,
            "request_id": request["request_id"],
            "ok": true,
            "result": {
                "method": request["method"],
                "params": request["params"],
            }
        })
    }

    struct Fixture {
        root: TestRoot,
        data: PathBuf,
        grant_path: PathBuf,
        env: CliEnv,
    }

    impl Fixture {
        fn new(tag: &str) -> Self {
            let root = TestRoot::new(tag);
            let data = root.0.join("data");
            fs::create_dir_all(&data).unwrap();
            let grants = data.join("research").join("grants");
            fs::create_dir_all(&grants).unwrap();
            let grant_path = grants.join("grant_01.json");
            let grant = json!({
                "grant_id": "grant_01",
                "expires_at": u64::MAX,
                "token": "secret-token",
                "study_id": "study_1",
                "data_dir": data.to_string_lossy(),
            });
            fs::write(&grant_path, grant.to_string()).unwrap();
            fs::set_permissions(&grant_path, fs::Permissions::from_mode(0o600)).unwrap();
            let env = CliEnv {
                grant_env: Some(grant_path.to_string_lossy().into_owned()),
                runtime_root: Some(root.0.clone()),
                timeout: Duration::from_secs(2),
            };
            Self {
                root,
                data,
                grant_path,
                env,
            }
        }

        fn run(&self, args: &[&str]) -> (i32, Value, String) {
            self.run_with_env(args, &self.env)
        }

        fn run_with_env(&self, args: &[&str], env: &CliEnv) -> (i32, Value, String) {
            let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = execute(&args, env, &mut out, &mut err);
            let text = String::from_utf8(out).unwrap();
            let value: Value =
                serde_json::from_str(text.trim()).expect("stdout must be one JSON value");
            (code, value, String::from_utf8(err).unwrap())
        }

        fn write_config(&self, name: &str, value: Value) -> String {
            let path = self.root.0.join(name);
            fs::write(&path, value.to_string()).unwrap();
            path.to_string_lossy().into_owned()
        }
    }

    #[test]
    fn maps_all_documented_commands_to_protocol_requests() {
        let fixture = Fixture::new("commands");
        let _server = FakeServer::start(&fixture.root.0, &fixture.data, echo_responder);

        let (code, response, _) = fixture.run(&["capabilities"]);
        assert_eq!(code, 0);
        assert_eq!(response["ok"], true);
        assert_eq!(response["result"]["method"], "capabilities");
        assert_eq!(response["result"]["params"], json!({}));

        let config = fixture.write_config(
            "experiment.json",
            json!({"strategy": "Baseline", "search": {"seed": 42}}),
        );
        let (code, response, _) = fixture.run(&[
            "experiment",
            "validate",
            "--file",
            &config,
            "--request-id",
            "req-42",
        ]);
        assert_eq!(code, 0);
        assert_eq!(response["request_id"], "req-42");
        assert_eq!(response["result"]["method"], "experiment.validate");
        assert_eq!(
            response["result"]["params"],
            json!({"study_id": "study_1", "strategy": "Baseline", "search": {"seed": 42}})
        );

        let config_with_study = fixture.write_config(
            "submit.json",
            json!({"study_id": "study_other", "strategy": "Baseline"}),
        );
        let (code, response, _) = fixture.run(&[
            "experiment",
            "submit",
            "--file",
            &config_with_study,
            "--request-id",
            "submit-1",
        ]);
        assert_eq!(code, 0);
        assert_eq!(response["request_id"], "submit-1");
        assert_eq!(response["result"]["method"], "experiment.submit");
        assert_eq!(
            response["result"]["params"],
            json!({"study_id": "study_other", "strategy": "Baseline"})
        );

        let (code, response, _) =
            fixture.run(&["experiment", "list", "--limit", "10", "--offset", "5"]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "experiment.list");
        assert_eq!(
            response["result"]["params"],
            json!({"study_id": "study_1", "limit": 10, "offset": 5})
        );

        let (code, response, _) = fixture.run(&["experiment", "list", "--study", "study_x"]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["params"], json!({"study_id": "study_x"}));

        let (code, response, _) = fixture.run(&["study", "get", "study_x"]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "study.get");
        assert_eq!(response["result"]["params"], json!({"study_id": "study_x"}));

        let (code, response, _) = fixture.run(&["experiment", "get", "run_9"]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "experiment.get");
        assert_eq!(
            response["result"]["params"],
            json!({"study_id": "study_1", "run_id": "run_9"})
        );

        let (code, response, _) =
            fixture.run(&["experiment", "report", "--run-id", "run_9", "--limit", "20"]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "experiment.report");
        assert_eq!(
            response["result"]["params"],
            json!({"study_id": "study_1", "run_id": "run_9", "limit": 20})
        );

        let (code, response, _) = fixture.run(&["experiment", "trials", "run_9", "--offset", "3"]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "experiment.trials");
        assert_eq!(
            response["result"]["params"],
            json!({"study_id": "study_1", "run_id": "run_9", "offset": 3})
        );

        for action in ["pause", "resume", "cancel"] {
            let (code, response, _) = fixture.run(&["experiment", action, "run_9"]);
            assert_eq!(code, 0, "{action}");
            assert_eq!(response["result"]["method"], format!("experiment.{action}"));
            assert_eq!(
                response["result"]["params"],
                json!({"study_id": "study_1", "run_id": "run_9"})
            );
        }

        let (code, response, _) = fixture.run(&[
            "experiment",
            "compare",
            "--baseline",
            "run_base",
            "--candidate",
            "run_cand",
        ]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "experiment.compare");
        assert_eq!(
            response["result"]["params"],
            json!({
                "study_id": "study_1",
                "baseline_id": "run_base",
                "candidate_id": "run_cand"
            })
        );

        let recommendation = fixture.write_config(
            "recommendation.json",
            json!({"run_id": "run_9", "summary": "更稳定"}),
        );
        let (code, response, _) =
            fixture.run(&["recommendation", "submit", "--file", &recommendation]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "recommendation.submit");
        assert_eq!(
            response["result"]["params"],
            json!({"study_id": "study_1", "run_id": "run_9", "summary": "更稳定"})
        );

        let (code, response, _) = fixture.run(&["experiment.get", "run_9"]);
        assert_eq!(code, 0);
        assert_eq!(response["result"]["method"], "experiment.get");

        let requests = _server.requests();
        assert_eq!(requests.len(), 15);
        for request in &requests {
            assert_eq!(request["protocol_version"], 1);
            assert_eq!(request["grant_id"], "grant_01");
            assert_eq!(request["token"], "secret-token");
            assert!(protocol::is_valid_request_id(
                request["request_id"].as_str().unwrap()
            ));
            assert!(request["params"].is_object());
        }
    }

    #[test]
    fn grant_flag_overrides_environment_and_missing_grant_fails_closed() {
        let fixture = Fixture::new("grant");
        let _server = FakeServer::start(&fixture.root.0, &fixture.data, echo_responder);
        let alternate = fixture.root.0.join("alternate.json");
        fs::write(
            &alternate,
            json!({
                "grant_id": "grant_02",
                "expires_at": u64::MAX,
                "token": "other-token",
                "study_id": "study_2",
                "data_dir": fixture.data.to_string_lossy(),
            })
            .to_string(),
        )
        .unwrap();
        fs::set_permissions(&alternate, fs::Permissions::from_mode(0o600)).unwrap();
        let (code, _response, _) = fixture.run(&[
            "capabilities",
            "--grant",
            alternate.to_string_lossy().as_ref(),
        ]);
        assert_eq!(code, 0);
        let requests = _server.requests();
        assert_eq!(requests.last().unwrap()["grant_id"], "grant_02");
        assert_eq!(requests.last().unwrap()["token"], "other-token");

        let no_grant_env = CliEnv {
            grant_env: None,
            runtime_root: Some(fixture.root.0.clone()),
            timeout: Duration::from_secs(2),
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let args = vec!["capabilities".to_owned()];
        let code = execute(&args, &no_grant_env, &mut out, &mut err);
        assert_eq!(code, 4);
        let value: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(value["ok"], false);
        assert_eq!(value["error"]["code"], codes::UNAUTHORIZED);
        assert!(!String::from_utf8_lossy(&err).is_empty());

        fs::remove_file(&fixture.grant_path).unwrap();
        let (code, response, _) = fixture.run(&["capabilities"]);
        assert_eq!(code, 4);
        assert_eq!(response["error"]["code"], codes::UNAUTHORIZED);
    }

    #[test]
    fn returns_structured_errors_for_usage_config_and_missing_endpoint() {
        let fixture = Fixture::new("errors");
        let (code, response, _) = fixture.run(&["capabilities"]);
        assert_eq!(code, 3);
        assert_eq!(response["error"]["code"], codes::NOT_RUNNING);
        assert_eq!(response["protocol_version"], 1);
        assert!(protocol::is_valid_request_id(
            response["request_id"].as_str().unwrap()
        ));

        let (code, response, _) = fixture.run(&["--request-id", "req-local", "unknown", "command"]);
        assert_eq!(code, 2);
        assert_eq!(response["error"]["code"], codes::INVALID_REQUEST);
        assert_eq!(response["request_id"], "req-local");

        let (code, response, _) = fixture.run(&["--bogus", "capabilities"]);
        assert_eq!(code, 2);
        assert_eq!(response["error"]["code"], codes::INVALID_REQUEST);

        let (code, response, _) = fixture.run(&["experiment", "validate"]);
        assert_eq!(code, 2);
        assert_eq!(response["error"]["code"], codes::INVALID_REQUEST);

        let bad = fixture.write_config("bad.json", json!({"ok": true}));
        fs::write(&bad, "{not json").unwrap();
        let (code, response, _) = fixture.run(&["experiment", "validate", "--file", &bad]);
        assert_eq!(code, 6);
        assert_eq!(response["error"]["code"], codes::INVALID_CONFIG);

        let not_object = fixture.write_config("array.json", json!([1, 2]));
        let (code, response, _) = fixture.run(&["experiment", "validate", "--file", &not_object]);
        assert_eq!(code, 6);
        assert_eq!(response["error"]["code"], codes::INVALID_CONFIG);

        let (code, response, _) = fixture.run(&["model.enable", "x"]);
        assert_eq!(code, 5);
        assert_eq!(response["error"]["code"], codes::FORBIDDEN);

        let config = fixture.write_config("experiment.json", json!({"strategy": "Baseline"}));
        let (code, response, _) = fixture.run(&["experiment", "list", "--file", &config]);
        assert_eq!(code, 2);
        assert_eq!(response["error"]["code"], codes::INVALID_REQUEST);

        // Endpoint exists but closed.
        let paths = runtime::endpoint_paths(&fixture.data, Some(&fixture.root.0)).unwrap();
        runtime::ensure_runtime_dir(&paths, Some(&fixture.root.0)).unwrap();
        fs::write(
            &paths.endpoint_file,
            json!({
                "protocol_version": 1,
                "instance_id": "i",
                "data_dir": paths.data_dir.to_string_lossy(),
                "endpoint": paths.address,
                "transport": paths.transport,
                "listening": false,
            })
            .to_string(),
        )
        .unwrap();
        let (code, response, _) = fixture.run(&["capabilities"]);
        assert_eq!(code, 3);
        assert_eq!(response["error"]["code"], codes::NOT_RUNNING);
        fs::remove_file(&paths.endpoint_file).unwrap();
    }

    #[test]
    fn maps_business_errors_to_exit_codes_and_keeps_response_envelope() {
        let fixture = Fixture::new("business");
        let _server = FakeServer::start(&fixture.root.0, &fixture.data, |request| {
            json!({
                "protocol_version": 1,
                "request_id": request["request_id"],
                "ok": false,
                "error": {"code": "quota_exceeded", "message": "研究额度已用尽"}
            })
        });
        let (code, response, err) = fixture.run(&["capabilities", "--request-id", "quota-1"]);
        assert_eq!(code, 9);
        assert_eq!(response["ok"], false);
        assert_eq!(response["request_id"], "quota-1");
        assert_eq!(response["error"]["code"], "quota_exceeded");
        assert_eq!(response["error"]["message"], "研究额度已用尽");
        assert!(err.contains("quota_exceeded"));
        assert!(response.get("result").is_none());
    }

    #[test]
    fn rejects_invalid_business_responses_and_normalizes_transport_errors() {
        let fixture = Fixture::new("invalid-response");
        let server = FakeServer::start(&fixture.root.0, &fixture.data, |_request| {
            json!({
                "protocol_version": 1,
                "request_id": "wrong-id",
                "ok": true,
                "result": {}
            })
        });
        let (code, response, _) = fixture.run(&["capabilities"]);
        assert_eq!(code, 11);
        assert_eq!(response["error"]["code"], codes::ENGINE_UNAVAILABLE);
        drop(server);

        let server = FakeServer::start(&fixture.root.0, &fixture.data, |_| {
            json!({
                "protocol_version": 1,
                "request_id": null,
                "ok": false,
                "error": {"code": "queue_full", "message": "连接数已达上限"}
            })
        });
        let (code, response, _) = fixture.run(&["capabilities", "--request-id", "q-1"]);
        assert_eq!(code, 10);
        assert_eq!(response["request_id"], "q-1");
        assert_eq!(response["error"]["code"], "queue_full");
        drop(server);
        let _ = fixture.root;
    }

    #[test]
    fn indicator_import_uses_the_indicator_grant_and_maps_the_file_path() {
        let fixture = Fixture::new("indicator-import");
        let _server = FakeServer::start(&fixture.root.0, &fixture.data, echo_responder);
        let indicator_grant_path = runtime::indicator_grant_path(&fixture.data);
        let indicator_grant = json!({
            "grant_id": protocol::INDICATOR_GRANT_ID,
            "expires_at": u64::MAX,
            "token": "indicator-token",
            "study_id": protocol::INDICATOR_STUDY_ID,
            "data_dir": fixture.data.to_string_lossy(),
        });
        fs::create_dir_all(indicator_grant_path.parent().unwrap()).unwrap();
        fs::write(&indicator_grant_path, indicator_grant.to_string()).unwrap();
        fs::set_permissions(&indicator_grant_path, fs::Permissions::from_mode(0o600)).unwrap();
        let env = CliEnv {
            grant_env: Some(indicator_grant_path.to_string_lossy().into_owned()),
            runtime_root: fixture.env.runtime_root.clone(),
            timeout: fixture.env.timeout,
        };
        let indicator_path = fixture.write_config(
            "agent-indicator.json",
            json!({
                "title": "Agent 指标",
                "pane": "price",
                "plots": [{"title": "收盘", "value": "close"}]
            }),
        );
        let args = [
            "indicator",
            "import",
            "--file",
            &indicator_path,
            "--no-activate",
        ];
        let (code, response, _) = fixture.run_with_env(&args, &env);
        assert_eq!(code, 0);
        assert_eq!(response["ok"], true);
        assert_eq!(response["result"]["method"], "indicator.import");
        let canonical = fs::canonicalize(&indicator_path)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            response["result"]["params"],
            json!({"path": canonical, "activate": false})
        );

        let requests = _server.requests();
        let last = requests.last().unwrap();
        assert_eq!(last["grant_id"], protocol::INDICATOR_GRANT_ID);
        assert_eq!(last["token"], "indicator-token");
        assert_eq!(last["method"], "indicator.import");
    }
}
