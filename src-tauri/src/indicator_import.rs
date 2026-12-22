//! Managing JSON chart indicators through the local `btc-select-ctl` channel.
//!
//! The control server authenticates and routes indicator methods here. This
//! bridge reads imported files, hands operations to the main window (which owns
//! the indicator store and JSON formula validator), and waits for the result so
//! the CLI gets a real success, validation, or lookup error.
use crate::control::{Dispatcher, EngineDispatcher};
use crate::engine::Engine;
use crate::protocol::{self, codes};
use crate::runtime;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fmt::Write as _,
    fs,
    path::Path,
    sync::{mpsc, Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn random_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|error| format!("无法生成指标通道凭据: {error}"))?;
    let mut token = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut token, "{byte:02x}");
    }
    Ok(token)
}

/// Generate the separate indicator grant consumed by `btc-select-ctl`.
///
/// It lives in its own `<data>/indicator-agent/grant.json`, separate from the
/// research grants directory. Its id is reserved and the control server only
/// permits indicator methods for it; it is not a research authorization.
pub fn ensure_agent_grant(data_dir: &Path) -> Result<std::path::PathBuf, String> {
    let grant_file = runtime::indicator_grant_path(data_dir);
    let grant_dir = grant_file
        .parent()
        .ok_or_else(|| "指标授权路径无效".to_owned())?;
    fs::create_dir_all(grant_dir).map_err(|error| format!("无法创建指标授权目录: {error}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&grant_dir, fs::Permissions::from_mode(0o700));
    }

    let data_dir = runtime::canonical_data_dir(data_dir);
    let payload = json!({
        "grant_id": protocol::INDICATOR_GRANT_ID,
        "token": random_token()?,
        "study_id": protocol::INDICATOR_STUDY_ID,
        "data_dir": data_dir.to_string_lossy(),
        "expires_at": now_ms().saturating_add(10 * 365 * 24 * 60 * 60 * 1000),
    });
    let bytes =
        serde_json::to_vec(&payload).map_err(|error| format!("无法编码指标通道授权: {error}"))?;
    crate::control::atomic_write_private(&grant_file, &bytes)
        .map_err(|error| format!("无法写入指标通道授权: {error}"))?;
    Ok(grant_file)
}

/// Pending request/response correlation between the control thread and the
/// main window. The window validates with the same TypeScript parser used by
/// file picker imports and answers through the `indicator_request_result` command.
pub struct IndicatorBridge {
    app: AppHandle,
    pending: Mutex<HashMap<String, mpsc::SyncSender<Value>>>,
}

impl IndicatorBridge {
    pub fn new(app: AppHandle) -> Self {
        Self {
            app,
            pending: Mutex::new(HashMap::new()),
        }
    }

    pub fn complete(&self, ack: &Value) -> Result<(), String> {
        let request_id = ack
            .get("request_id")
            .and_then(Value::as_str)
            .filter(|value| protocol::is_valid_request_id(value))
            .ok_or("缺少有效的指标操作请求编号")?;
        if ack.get("ok").and_then(Value::as_bool).is_none() {
            return Err("指标操作响应缺少 ok".into());
        }
        let sender = {
            let mut pending = self
                .pending
                .lock()
                .map_err(|_| "指标操作等待队列不可用".to_owned())?;
            pending
                .remove(request_id)
                .ok_or("没有等待中的指标操作请求")?
        };
        sender
            .send(ack.clone())
            .map_err(|_| "指标操作请求已经超时".to_owned())
    }

    fn request_from_envelope(&self, envelope: &Value) -> Result<Value, String> {
        let request_id = match envelope.get("request_id").and_then(Value::as_str) {
            Some(value) if protocol::is_valid_request_id(value) => value.to_owned(),
            _ => {
                return Ok(protocol::error_envelope(
                    None,
                    codes::INVALID_REQUEST,
                    "缺少有效的请求编号",
                ))
            }
        };
        let method = match envelope.get("method").and_then(Value::as_str) {
            Some(value) if protocol::is_indicator_method(value) => value,
            _ => {
                return Ok(protocol::error_envelope(
                    Some(&request_id),
                    codes::INVALID_REQUEST,
                    "不支持的指标操作",
                ))
            }
        };
        let params = envelope
            .get("params")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let event = if method == "indicator.import" {
            let path_text = match params.get("path").and_then(Value::as_str) {
                Some(value) if !value.is_empty() && !value.contains('\0') => value,
                _ => {
                    return Ok(protocol::error_envelope(
                        Some(&request_id),
                        codes::INVALID_REQUEST,
                        "缺少指标文件路径",
                    ))
                }
            };
            let path = Path::new(path_text);
            if !path.is_absolute() {
                return Ok(protocol::error_envelope(
                    Some(&request_id),
                    codes::INVALID_CONFIG,
                    "指标文件路径必须是绝对路径",
                ));
            }
            let metadata = match fs::metadata(path) {
                Ok(metadata) if metadata.is_file() => metadata,
                _ => {
                    return Ok(protocol::error_envelope(
                        Some(&request_id),
                        codes::INVALID_CONFIG,
                        "指标文件不存在或不是普通文件",
                    ))
                }
            };
            if metadata.len() > protocol::MAX_INDICATOR_FILE_BYTES as u64 {
                return Ok(protocol::error_envelope(
                    Some(&request_id),
                    codes::INVALID_CONFIG,
                    "指标文件超过 128 KB 上限",
                ));
            }
            let content = match fs::read_to_string(path) {
                Ok(content) => content,
                Err(_) => {
                    return Ok(protocol::error_envelope(
                        Some(&request_id),
                        codes::INVALID_CONFIG,
                        "无法以 UTF-8 读取指标文件",
                    ))
                }
            };
            let json_text = content.trim_start_matches('\u{feff}');
            match serde_json::from_str::<Value>(json_text) {
                Ok(Value::Object(_)) => {}
                _ => {
                    return Ok(protocol::error_envelope(
                        Some(&request_id),
                        codes::INVALID_CONFIG,
                        "指标文件必须是 JSON 对象",
                    ))
                }
            }
            let activate = params
                .get("activate")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let file_name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("indicator.json")
                .to_owned();

            json!({
                "request_id": request_id,
                "method": method,
                "params": {
                    "file_name": file_name,
                    "content": content,
                    "activate": activate,
                },
            })
        } else {
            json!({
                "request_id": request_id,
                "method": method,
                "params": params,
            })
        };
        let (sender, receiver) = mpsc::sync_channel(1);
        {
            let mut pending = self
                .pending
                .lock()
                .map_err(|_| "指标操作等待队列不可用".to_owned())?;
            if pending.contains_key(&request_id) {
                return Ok(protocol::error_envelope(
                    Some(&request_id),
                    codes::CONFLICT,
                    "相同 request_id 的指标操作正在进行",
                ));
            }
            pending.insert(request_id.clone(), sender);
        }
        if let Err(error) = self
            .app
            .emit_to("main", protocol::INDICATOR_REQUEST_EVENT, event)
        {
            if let Ok(mut pending) = self.pending.lock() {
                pending.remove(&request_id);
            }
            return Ok(protocol::error_envelope(
                Some(&request_id),
                codes::ENGINE_UNAVAILABLE,
                &format!("无法通知主窗口: {error}"),
            ));
        }

        match receiver.recv_timeout(REQUEST_TIMEOUT) {
            Ok(ack) => Ok(response_from_ack(&request_id, &ack)),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = self.pending.lock().map(|mut p| p.remove(&request_id));
                Err("指标操作等待主窗口超时".into())
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let _ = self.pending.lock().map(|mut p| p.remove(&request_id));
                Err("指标操作响应通道已中断".into())
            }
        }
    }
}

fn response_from_ack(request_id: &str, ack: &Value) -> Value {
    if ack.get("ok").and_then(Value::as_bool) == Some(true) {
        json!({
            "protocol_version": protocol::PROTOCOL_VERSION,
            "request_id": request_id,
            "ok": true,
            "result": ack.get("result").cloned().unwrap_or_else(|| json!({})),
        })
    } else {
        let message = ack
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("指标操作失败");
        let code = ack
            .get("code")
            .and_then(Value::as_str)
            .filter(|code| {
                matches!(
                    *code,
                    "invalid_config" | "not_found" | "conflict" | "invalid_request"
                )
            })
            .unwrap_or(codes::INVALID_CONFIG);
        protocol::error_envelope(Some(request_id), code, &single_line_message(message))
    }
}

fn single_line_message(raw: &str) -> String {
    let normalized: String = raw
        .chars()
        .map(|character| {
            if character.is_whitespace() || character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect();
    let mut message = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
    if message.len() > 4000 {
        let mut end = 4000;
        while end > 0 && !message.is_char_boundary(end) {
            end -= 1;
        }
        message.truncate(end);
    }
    if message.is_empty() {
        "指标操作失败".into()
    } else {
        message
    }
}

/// Routes indicator control methods to the window bridge; all research
/// methods continue through the existing supervised Python engine.
pub struct IndicatorDispatcher {
    pub engine: Engine,
    pub bridge: Arc<IndicatorBridge>,
}

impl Dispatcher for IndicatorDispatcher {
    fn dispatch(&self, method: String, params: Value) -> Result<Value, String> {
        if method == "agent_request"
            && params
                .get("method")
                .and_then(Value::as_str)
                .is_some_and(protocol::is_indicator_method)
        {
            return self.bridge.request_from_envelope(&params);
        }
        EngineDispatcher {
            engine: self.engine.clone(),
        }
        .dispatch(method, params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "btc-select-indicator-{name}-{}-{nonce}",
            std::process::id()
        ))
    }

    #[test]
    fn ensures_a_valid_separate_indicator_grant() {
        let data = temp_dir("grant");
        fs::create_dir_all(&data).unwrap();
        let path = ensure_agent_grant(&data).unwrap();
        let raw = fs::read(&path).unwrap();
        let parsed: Value = serde_json::from_slice(&raw).unwrap();
        let grant = protocol::parse_grant(&raw).unwrap();
        assert_eq!(grant.grant_id, protocol::INDICATOR_GRANT_ID);
        assert_eq!(grant.study_id, protocol::INDICATOR_STUDY_ID);
        assert_eq!(
            runtime::canonical_data_dir(Path::new(&grant.data_dir)),
            runtime::canonical_data_dir(&data)
        );
        assert!(parsed["expires_at"].as_u64().unwrap() > now_ms());
        let _ = fs::remove_dir_all(data);
    }

    #[test]
    fn success_ack_becomes_a_protocol_response() {
        let ack = json!({
            "request_id": "req-1",
            "ok": true,
            "result": {"id": "btc-imported-test", "activated": true},
        });
        let response = response_from_ack("req-1", &ack);
        assert!(protocol::validate_business_response(&response, "req-1").is_ok());
    }

    #[test]
    fn failed_ack_becomes_an_invalid_config_error() {
        let ack = json!({
            "request_id": "req-2",
            "ok": false,
            "error": "指标文件格式错误：plots 缺失\n  notARealFunction(close)",
        });
        let response = response_from_ack("req-2", &ack);
        assert!(protocol::validate_business_response(&response, "req-2").is_ok());
        assert_eq!(response["ok"], false);
        assert_eq!(response["error"]["code"], codes::INVALID_CONFIG);
        assert_eq!(
            response["error"]["message"],
            "指标文件格式错误：plots 缺失 notARealFunction(close)"
        );
    }

    #[test]
    fn failed_ack_preserves_structured_lookup_error_code() {
        let ack = json!({
            "request_id": "req-3",
            "ok": false,
            "code": "not_found",
            "error": "未找到指标：missing-id",
        });
        let response = response_from_ack("req-3", &ack);
        assert!(protocol::validate_business_response(&response, "req-3").is_ok());
        assert_eq!(response["ok"], false);
        assert_eq!(response["error"]["code"], codes::NOT_FOUND);
        assert_eq!(response["error"]["message"], "未找到指标：missing-id");
    }
}
