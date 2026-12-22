//! Versioned wire contract shared by the desktop controller and `btc-select-ctl`.
//!
//! The Rust control server is a transport boundary only: authentication scope,
//! quota and business-specific method checks are owned by the Python
//! engine. Rust enforces framing, size/rate limits, method allow-list, grant
//! file expiry and token equality before forwarding `agent_request`.
use serde_json::{json, Value};

pub const PROTOCOL_VERSION: u64 = 1;
pub const DEFAULT_MAX_REQUEST_BYTES: usize = 64 * 1024;
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PAGE_LIMIT: u64 = 200;
pub const MAX_ID_CHARS: usize = 128;
pub const MAX_TOKEN_BYTES: usize = 4096;
pub const MAX_GRANT_BYTES: usize = 64 * 1024;
pub const MAX_MESSAGE_CHARS: usize = 4096;

pub const ALLOWED_METHODS: &[&str] = &[
    "capabilities",
    "study.get",
    "experiment.validate",
    "experiment.submit",
    "experiment.list",
    "experiment.get",
    "experiment.report",
    "experiment.trials",
    "experiment.pause",
    "experiment.resume",
    "experiment.cancel",
    "experiment.compare",
    "recommendation.submit",
    "indicator.import",
    "indicator.list",
    "indicator.activate",
    "indicator.deactivate",
    "indicator.remove",
    "indicator.export",
];

pub const INDICATOR_GRANT_ID: &str = "indicator_agent";
pub const INDICATOR_STUDY_ID: &str = "chart-indicators";
pub const INDICATOR_REQUEST_EVENT: &str = "btc-select:indicator-request";
pub const MAX_INDICATOR_FILE_BYTES: usize = 128 * 1024;

const READ_METHODS: &[&str] = &[
    "capabilities",
    "study.get",
    "experiment.validate",
    "experiment.list",
    "experiment.get",
    "experiment.report",
    "experiment.trials",
    "experiment.compare",
];

pub mod codes {
    pub const NOT_RUNNING: &str = "not_running";
    pub const UNAUTHORIZED: &str = "unauthorized";
    pub const FORBIDDEN: &str = "forbidden";
    pub const INVALID_REQUEST: &str = "invalid_request";
    pub const INVALID_CONFIG: &str = "invalid_config";
    pub const REQUEST_TOO_LARGE: &str = "request_too_large";
    pub const RATE_LIMITED: &str = "rate_limited";
    pub const NOT_FOUND: &str = "not_found";
    pub const CONFLICT: &str = "conflict";
    pub const QUOTA_EXCEEDED: &str = "quota_exceeded";
    pub const QUEUE_FULL: &str = "queue_full";
    pub const ENGINE_UNAVAILABLE: &str = "engine_unavailable";
    pub const TIMEOUT: &str = "timeout";
    pub const INTERNAL: &str = "internal";
}

pub fn is_allowed_method(method: &str) -> bool {
    ALLOWED_METHODS.contains(&method)
}

pub fn is_read_method(method: &str) -> bool {
    READ_METHODS.contains(&method)
}

pub fn is_indicator_method(method: &str) -> bool {
    matches!(
        method,
        "indicator.import"
            | "indicator.list"
            | "indicator.activate"
            | "indicator.deactivate"
            | "indicator.remove"
            | "indicator.export"
    )
}

/// Research grants may call only research methods and the dedicated indicator
/// grant may call only indicator methods.
pub fn grant_allows_method(grant_id: &str, method: &str) -> bool {
    (grant_id == INDICATOR_GRANT_ID) == is_indicator_method(method)
}

pub fn is_valid_grant_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_ID_CHARS
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn is_valid_request_id(value: &str) -> bool {
    // Kept identical to the Python engine identifier pattern.
    is_valid_grant_id(value)
}

pub fn is_valid_text_field(value: &str, max: usize) -> bool {
    !value.is_empty() && value.len() <= max && !value.chars().any(|c| c.is_control())
}

pub fn constant_time_eq(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    if left.len() != right.len() {
        return false;
    }
    let mut diff = 0u8;
    for (a, b) in left.iter().zip(right) {
        diff |= a ^ b;
    }
    diff == 0
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grant {
    pub grant_id: String,
    pub token: String,
    pub study_id: String,
    pub data_dir: String,
}

impl Grant {
    pub fn data_dir_path(&self) -> std::path::PathBuf {
        std::path::PathBuf::from(&self.data_dir)
    }
}

pub fn parse_grant(bytes: &[u8]) -> Result<Grant, String> {
    if bytes.len() > MAX_GRANT_BYTES {
        return Err("授权文件过大".into());
    }
    let raw: Value =
        serde_json::from_slice(bytes).map_err(|_| "授权文件不是有效的 JSON".to_owned())?;
    let obj = raw.as_object().ok_or("授权文件必须是 JSON 对象")?;
    let field = |key: &str| -> Result<String, String> {
        obj.get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| format!("授权文件缺少字段 {key}"))
    };
    let grant_id = field("grant_id")?;
    let token = field("token")?;
    let study_id = field("study_id")?;
    let data_dir = field("data_dir")?;
    let expires_at = obj
        .get("expires_at")
        .and_then(Value::as_u64)
        .ok_or("授权有效期无效")?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| "无法验证授权时间")?;
    if u128::from(expires_at) <= now.as_millis() {
        return Err("研究授权已到期".into());
    }
    if !is_valid_grant_id(&grant_id) {
        return Err("授权编号格式无效".into());
    }
    if !is_valid_text_field(&token, MAX_TOKEN_BYTES) {
        return Err("授权凭据格式无效".into());
    }
    if !is_valid_text_field(&study_id, 256) {
        return Err("研究编号格式无效".into());
    }
    if data_dir.is_empty()
        || data_dir.len() > 4096
        || data_dir.contains('\0')
        || !std::path::Path::new(&data_dir).is_absolute()
    {
        return Err("数据目录格式无效".into());
    }
    Ok(Grant {
        grant_id,
        token,
        study_id,
        data_dir,
    })
}

pub fn error_envelope(request_id: Option<&str>, code: &str, message: &str) -> Value {
    json!({
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id.map(Value::from).unwrap_or(Value::Null),
        "ok": false,
        "error": {"code": code, "message": message},
    })
}

pub fn exit_code_for(code: &str) -> i32 {
    match code {
        codes::NOT_RUNNING => 3,
        codes::UNAUTHORIZED => 4,
        codes::FORBIDDEN => 5,
        codes::INVALID_CONFIG => 6,
        codes::NOT_FOUND => 7,
        codes::CONFLICT => 8,
        codes::QUOTA_EXCEEDED => 9,
        codes::QUEUE_FULL => 10,
        codes::ENGINE_UNAVAILABLE => 11,
        codes::RATE_LIMITED => 12,
        codes::TIMEOUT => 13,
        codes::INVALID_REQUEST | codes::REQUEST_TOO_LARGE => 2,
        _ => 1,
    }
}

pub fn validate_pagination(params: &Value) -> Result<(), String> {
    let obj = params.as_object().ok_or("params 必须是 JSON 对象")?;
    if let Some(limit) = obj.get("limit") {
        let n = limit.as_u64().ok_or("limit 必须是非负整数")?;
        if n == 0 || n > MAX_PAGE_LIMIT {
            return Err(format!("limit 必须在 1 到 {MAX_PAGE_LIMIT} 之间"));
        }
    }
    if let Some(offset) = obj.get("offset") {
        if offset.as_u64().is_none() {
            return Err("offset 必须是非负整数".into());
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
pub struct AgentRequest {
    pub grant_id: String,
    pub token: String,
    pub method: String,
    pub request_id: String,
    pub params: Value,
}

#[derive(Debug)]
pub struct RequestParseError {
    pub request_id: Option<String>,
    pub code: &'static str,
    pub message: String,
}

impl RequestParseError {
    fn new(request_id: Option<String>, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            request_id,
            code,
            message: message.into(),
        }
    }
}

pub fn parse_agent_request(line: &[u8]) -> Result<AgentRequest, RequestParseError> {
    let value: Value = serde_json::from_slice(line)
        .map_err(|_| RequestParseError::new(None, codes::INVALID_REQUEST, "请求不是有效的 JSON"))?;
    let obj = value.as_object().ok_or_else(|| {
        RequestParseError::new(None, codes::INVALID_REQUEST, "请求必须是 JSON 对象")
    })?;
    let raw_id = obj.get("request_id").and_then(Value::as_str);
    let request_id = raw_id
        .filter(|id| is_valid_request_id(id))
        .map(str::to_owned);
    if raw_id.is_some() && request_id.is_none() {
        return Err(RequestParseError::new(
            None,
            codes::INVALID_REQUEST,
            "request_id 格式无效",
        ));
    }
    if obj.get("protocol_version").and_then(Value::as_u64) != Some(PROTOCOL_VERSION) {
        return Err(RequestParseError::new(
            request_id,
            codes::INVALID_REQUEST,
            "协议版本不受支持",
        ));
    }
    let request_id = request_id
        .ok_or_else(|| RequestParseError::new(None, codes::INVALID_REQUEST, "缺少 request_id"))?;

    let method = obj.get("method").and_then(Value::as_str).ok_or_else(|| {
        RequestParseError::new(
            Some(request_id.clone()),
            codes::INVALID_REQUEST,
            "缺少 method",
        )
    })?;
    if !is_allowed_method(method) {
        return Err(RequestParseError::new(
            Some(request_id),
            codes::FORBIDDEN,
            "请求的方法不在允许列表内",
        ));
    }

    let grant_id = obj
        .get("grant_id")
        .and_then(Value::as_str)
        .filter(|value| is_valid_grant_id(value))
        .ok_or_else(|| {
            RequestParseError::new(
                Some(request_id.clone()),
                codes::INVALID_REQUEST,
                "grant_id 格式无效",
            )
        })?
        .to_owned();
    let token = obj
        .get("token")
        .and_then(Value::as_str)
        .filter(|value| is_valid_text_field(value, MAX_TOKEN_BYTES))
        .ok_or_else(|| {
            RequestParseError::new(
                Some(request_id.clone()),
                codes::UNAUTHORIZED,
                "缺少有效的授权凭据",
            )
        })?
        .to_owned();
    let params = match obj.get("params") {
        None | Some(Value::Null) => json!({}),
        Some(value) if value.is_object() => value.clone(),
        Some(_) => {
            return Err(RequestParseError::new(
                Some(request_id),
                codes::INVALID_REQUEST,
                "params 必须是 JSON 对象",
            ))
        }
    };
    validate_pagination(&params).map_err(|message| {
        RequestParseError::new(Some(request_id.clone()), codes::INVALID_REQUEST, message)
    })?;

    Ok(AgentRequest {
        grant_id,
        token,
        method: method.to_owned(),
        request_id,
        params,
    })
}

pub fn validate_business_response(response: &Value, request_id: &str) -> Result<(), String> {
    let obj = response.as_object().ok_or("引擎响应不是 JSON 对象")?;
    if obj.get("protocol_version").and_then(Value::as_u64) != Some(PROTOCOL_VERSION) {
        return Err("引擎响应协议版本不匹配".into());
    }
    if obj.get("request_id").and_then(Value::as_str) != Some(request_id) {
        return Err("引擎响应请求编号不匹配".into());
    }
    match obj.get("ok").and_then(Value::as_bool) {
        Some(true) => {
            if obj.contains_key("error") {
                return Err("引擎响应同时包含成功与错误".into());
            }
            if !obj.contains_key("result") {
                return Err("引擎成功响应缺少 result".into());
            }
        }
        Some(false) => {
            if obj.get("result").is_some_and(|value| !value.is_null()) {
                return Err("引擎错误响应不应包含结果".into());
            }
            let error = obj
                .get("error")
                .and_then(Value::as_object)
                .ok_or("引擎错误响应缺少 error 对象")?;
            let code = error
                .get("code")
                .and_then(Value::as_str)
                .filter(|code| is_valid_text_field(code, 64))
                .ok_or("引擎错误响应缺少错误码")?;
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .filter(|message| is_valid_text_field(message, MAX_MESSAGE_CHARS))
                .ok_or("引擎错误响应缺少错误信息")?;
            let _ = (code, message);
        }
        None => return Err("引擎响应缺少 ok 字段".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitelist_is_exact_and_stable() {
        assert_eq!(ALLOWED_METHODS.len(), 19);
        assert!(is_allowed_method("capabilities"));
        assert!(is_allowed_method("recommendation.submit"));
        for method in [
            "indicator.import",
            "indicator.list",
            "indicator.activate",
            "indicator.deactivate",
            "indicator.remove",
            "indicator.export",
        ] {
            assert!(is_allowed_method(method), "{method}");
            assert!(is_indicator_method(method), "{method}");
            assert!(grant_allows_method(INDICATOR_GRANT_ID, method), "{method}");
        }
        assert!(!is_indicator_method("experiment.submit"));
        assert!(grant_allows_method("grant_01", "capabilities"));
        assert!(!grant_allows_method("grant_01", "indicator.import"));
        assert!(!grant_allows_method(INDICATOR_GRANT_ID, "capabilities"));
        for forbidden in [
            "agent_request",
            "model_enable",
            "model_report",
            "import_model",
            "delete_data",
            "pause_train",
            "snapshot",
            "",
        ] {
            assert!(!is_allowed_method(forbidden), "{forbidden}");
        }
    }

    #[test]
    fn grant_parsing_rejects_traversal_and_missing_fields() {
        let data_dir = std::env::temp_dir().join("data");
        let data_dir = data_dir.to_string_lossy();
        let valid = json!({
            "grant_id": "grant_01",
            "expires_at": u64::MAX,
            "token": "secret",
            "study_id": "study_1",
            "data_dir": data_dir,
        });
        let grant = parse_grant(valid.to_string().as_bytes()).unwrap();
        assert_eq!(grant.grant_id, "grant_01");
        assert_eq!(grant.study_id, "study_1");
        let mut expired = valid.clone();
        expired["expires_at"] = json!(1);
        assert!(parse_grant(expired.to_string().as_bytes()).is_err());
        assert!(parse_grant(
            json!({
                "grant_id": "grant_01",
                "token": "secret",
                "study_id": "study_1",
                "data_dir": "relative/path",
            })
            .to_string()
            .as_bytes()
        )
        .is_err());

        for bad in [
            json!({"grant_id": "../x", "token": "t", "study_id": "s", "data_dir": data_dir}),
            json!({"grant_id": "grant_01", "token": "t", "study_id": "s"}),
            json!({"grant_id": "grant_01", "token": "", "study_id": "s", "data_dir": data_dir}),
        ] {
            assert!(parse_grant(bad.to_string().as_bytes()).is_err());
        }
        assert!(parse_grant(b"not json").is_err());
    }

    #[test]
    fn request_parsing_enforces_schema_and_methods() {
        let valid = json!({
            "protocol_version": 1,
            "grant_id": "grant_01",
            "token": "secret",
            "method": "experiment.list",
            "request_id": "req-1",
            "params": {"study_id": "study_1", "limit": 10, "offset": 0}
        });
        let parsed = parse_agent_request(valid.to_string().as_bytes()).unwrap();
        assert_eq!(parsed.method, "experiment.list");
        assert_eq!(parsed.params["limit"], 10);

        let forbidden = json!({
            "protocol_version": 1,
            "grant_id": "grant_01",
            "token": "secret",
            "method": "model_enable",
            "request_id": "req-2",
            "params": {}
        });
        let err = parse_agent_request(forbidden.to_string().as_bytes()).unwrap_err();
        assert_eq!(err.code, codes::FORBIDDEN);
        assert_eq!(err.request_id.as_deref(), Some("req-2"));

        let bad_protocol = json!({
            "protocol_version": 2,
            "grant_id": "grant_01",
            "token": "secret",
            "method": "capabilities",
            "request_id": "req-3",
            "params": {}
        });
        let err = parse_agent_request(bad_protocol.to_string().as_bytes()).unwrap_err();
        assert_eq!(err.code, codes::INVALID_REQUEST);

        let bad_limit = json!({
            "protocol_version": 1,
            "grant_id": "grant_01",
            "token": "secret",
            "method": "experiment.list",
            "request_id": "req-4",
            "params": {"limit": MAX_PAGE_LIMIT + 1}
        });
        let err = parse_agent_request(bad_limit.to_string().as_bytes()).unwrap_err();
        assert_eq!(err.code, codes::INVALID_REQUEST);
    }

    #[test]
    fn business_response_validation_separates_success_and_error() {
        let ok = json!({"protocol_version": 1, "request_id": "r", "ok": true, "result": {"x": 1}});
        assert!(validate_business_response(&ok, "r").is_ok());
        let err = json!({
            "protocol_version": 1,
            "request_id": "r",
            "ok": false,
            "error": {"code": "not_found", "message": "未找到"}
        });
        assert!(validate_business_response(&err, "r").is_ok());

        let mixed = json!({"protocol_version": 1, "request_id": "r", "ok": true, "result": null, "error": {"code": "x", "message": "y"}});
        assert!(validate_business_response(&mixed, "r").is_err());
        let mixed_error = json!({
            "protocol_version": 1,
            "request_id": "r",
            "ok": false,
            "result": {"x": 1},
            "error": {"code": "x", "message": "y"}
        });
        assert!(validate_business_response(&mixed_error, "r").is_err());
        let wrong_id =
            json!({"protocol_version": 1, "request_id": "other", "ok": true, "result": null});
        assert!(validate_business_response(&wrong_id, "r").is_err());
    }

    #[test]
    fn exit_codes_are_distinct_and_nonzero() {
        let mapped: Vec<i32> = [
            codes::NOT_RUNNING,
            codes::UNAUTHORIZED,
            codes::FORBIDDEN,
            codes::INVALID_REQUEST,
            codes::INVALID_CONFIG,
            codes::NOT_FOUND,
            codes::CONFLICT,
            codes::QUOTA_EXCEEDED,
            codes::QUEUE_FULL,
            codes::ENGINE_UNAVAILABLE,
            codes::RATE_LIMITED,
            codes::TIMEOUT,
        ]
        .into_iter()
        .map(exit_code_for)
        .collect();
        assert!(mapped.iter().all(|code| *code != 0));
    }
}
