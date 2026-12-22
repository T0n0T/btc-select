#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use btc_select::{
    control::{ControlConfig, ControlServer, EngineDispatcher},
    engine::Engine,
    instance::InstanceLock,
    runtime,
};
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};
use tauri::{
    menu::{MenuBuilder, MenuEvent, MenuItemBuilder},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, LogicalSize, Manager, PhysicalPosition, Size, State, Theme, WebviewWindow,
};

const TICKER_WIDTH: f64 = 435.0;
const MAX_MODEL_UPLOAD_BYTES: usize = 64 * 1024 * 1024;
const PREFS_EVENT: &str = "btc-select:prefs";
const OPEN_SETTINGS_EVENT: &str = "btc-select:open-settings";

static QUITTING: AtomicBool = AtomicBool::new(false);
static STOPPED: AtomicBool = AtomicBool::new(false);
static MODEL_UPLOAD_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "linux")]
static THEME_PINNED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Debug)]
struct UiPrefs {
    x: i32,
    y: i32,
    visible: bool,
    transparent: bool,
    theme: String,
    color_scheme: String,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            x: 40,
            y: 40,
            visible: true,
            transparent: false,
            theme: "system".to_owned(),
            color_scheme: "us".to_owned(),
        }
    }
}

fn normalize_theme(raw: Option<&str>) -> String {
    match raw {
        Some("dark") => "dark".to_owned(),
        Some("light") => "light".to_owned(),
        _ => "system".to_owned(),
    }
}

fn normalize_color_scheme(raw: Option<&str>) -> String {
    match raw {
        Some("cn") => "cn".to_owned(),
        _ => "us".to_owned(),
    }
}

impl UiPrefs {
    fn load(data: &Path) -> Self {
        let raw: Value = fs::read(data.join("window.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let defaults = Self::default();
        Self {
            x: raw["x"].as_i64().map(|v| v as i32).unwrap_or(defaults.x),
            y: raw["y"].as_i64().map(|v| v as i32).unwrap_or(defaults.y),
            visible: raw["visible"].as_bool().unwrap_or(defaults.visible),
            transparent: raw["transparent"].as_bool().unwrap_or(defaults.transparent),
            theme: normalize_theme(raw["theme"].as_str()),
            color_scheme: normalize_color_scheme(raw["colorScheme"].as_str()),
        }
    }

    fn save(&self, data: &Path) {
        let payload = json!({
            "x": self.x,
            "y": self.y,
            "visible": self.visible,
            "transparent": self.transparent,
            "theme": self.theme,
            "colorScheme": self.color_scheme,
        });
        let _ = fs::write(data.join("window.json"), payload.to_string());
    }

    fn to_client_json(&self) -> Value {
        json!({
            "visible": self.visible,
            "transparent": self.transparent,
            "theme": self.theme,
            "colorScheme": self.color_scheme,
        })
    }
}

struct PrefsState(Mutex<UiPrefs>);

#[cfg(target_os = "windows")]
mod windows_util {
    use std::ffi::c_void;
    type Hwnd = *mut c_void;

    const GWL_EXSTYLE: i32 = -20;
    const WS_EX_TOOLWINDOW: isize = 0x80;
    const WS_EX_APPWINDOW: isize = 0x40000;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const SWP_FRAMECHANGED: u32 = 0x0020;

    extern "system" {
        fn GetWindowLongPtrW(hwnd: Hwnd, nIndex: i32) -> isize;
        fn SetWindowLongPtrW(hwnd: Hwnd, nIndex: i32, dwNewLong: isize) -> isize;
        fn SetWindowPos(
            hwnd: Hwnd,
            hwndInsertAfter: Hwnd,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            uFlags: u32,
        ) -> i32;
    }

    pub unsafe fn set_tool_window(hwnd: isize) {
        let ptr = hwnd as Hwnd;
        let ex_style = GetWindowLongPtrW(ptr, GWL_EXSTYLE);
        if ex_style == 0 {
            return;
        }
        let desired = (ex_style & !WS_EX_APPWINDOW) | WS_EX_TOOLWINDOW;
        if ex_style == desired {
            return;
        }
        SetWindowLongPtrW(ptr, GWL_EXSTYLE, desired);
        SetWindowPos(
            ptr,
            std::ptr::null_mut(),
            0,
            0,
            0,
            0,
            SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
        );
    }
}

fn apply_tool_window_style(window: &WebviewWindow) {
    #[cfg(target_os = "windows")]
    {
        if let Ok(hwnd) = window.hwnd() {
            unsafe {
                windows_util::set_tool_window(hwnd.0 as isize);
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = window;
}

fn ticker(app: &AppHandle) -> Result<WebviewWindow, String> {
    app.get_webview_window("ticker")
        .ok_or_else(|| "行情窗口不可用".into())
}

fn main_window(app: &AppHandle) -> Result<WebviewWindow, String> {
    app.get_webview_window("main")
        .ok_or_else(|| "主窗口不可用".into())
}

fn emit_prefs(app: &AppHandle, payload: &Value) {
    let _ = app.emit(PREFS_EVENT, payload);
}

fn update_prefs(app: &AppHandle, mutate: impl FnOnce(&mut UiPrefs)) -> Value {
    let snapshot = {
        let state = app.state::<PrefsState>();
        let mut prefs = state.0.lock().unwrap();
        mutate(&mut prefs);
        prefs.save(&app.state::<Engine>().data);
        prefs.to_client_json()
    };
    emit_prefs(app, &snapshot);
    snapshot
}

fn save_ticker_position(app: &AppHandle) {
    if let Ok(window) = ticker(app) {
        if window.is_visible().unwrap_or(false) && !window.is_minimized().unwrap_or(false) {
            if let Ok(pos) = window.outer_position() {
                let state = app.state::<PrefsState>();
                let mut prefs = state.0.lock().unwrap();
                if prefs.x != pos.x || prefs.y != pos.y {
                    prefs.x = pos.x;
                    prefs.y = pos.y;
                    prefs.save(&app.state::<Engine>().data);
                }
            }
        }
    }
}

fn set_app_theme(app: &AppHandle, mode: &str) -> Result<(), String> {
    let window = main_window(app)?;
    let theme = match mode {
        "dark" => Some(Theme::Dark),
        "light" => Some(Theme::Light),
        _ => None,
    };

    #[cfg(target_os = "linux")]
    {
        if theme.is_none() {
            if !THEME_PINNED.swap(false, Ordering::Relaxed) {
                return Ok(());
            }
            let result = window
                .set_theme(None)
                .and_then(|_| window.theme())
                .and_then(|system| window.set_theme(Some(system)));
            if let Err(err) = result {
                THEME_PINNED.store(true, Ordering::Relaxed);
                return Err(err.to_string());
            }
            return Ok(());
        }
        THEME_PINNED.store(true, Ordering::Relaxed);
    }

    window.set_theme(theme).map_err(|e| e.to_string())
}

fn show_main_window(app: &AppHandle) -> Result<(), String> {
    let window = main_window(app)?;
    window.show().map_err(|e| e.to_string())?;
    if window.is_minimized().map_err(|e| e.to_string())? {
        window.unminimize().map_err(|e| e.to_string())?;
    }
    window.set_focus().map_err(|e| e.to_string())
}

fn set_ticker_size(window: &WebviewWindow, height: f64) -> Result<(), String> {
    let size: Size = LogicalSize::new(TICKER_WIDTH, height).into();
    let _ = window.set_min_size(None::<Size>);
    let _ = window.set_max_size(None::<Size>);
    window.set_size(size).map_err(|e| e.to_string())?;
    let _ = window.set_min_size(Some(size));
    let _ = window.set_max_size(Some(size));
    Ok(())
}

fn restore_ticker_position(window: &WebviewWindow, x: i32, y: i32) {
    if window
        .monitor_from_point(f64::from(x), f64::from(y))
        .ok()
        .flatten()
        .is_some()
    {
        let _ = window.set_position(PhysicalPosition::new(x, y));
    }
}

fn set_ticker_visible_inner(app: &AppHandle, visible: bool) -> Result<(), String> {
    let window = ticker(app)?;
    if !visible {
        save_ticker_position(app);
        window.hide().map_err(|e| e.to_string())?;
        update_prefs(app, |p| p.visible = false);
        return Ok(());
    }
    let (x, y) = {
        let state = app.state::<PrefsState>();
        let prefs = state.0.lock().unwrap();
        (prefs.x, prefs.y)
    };
    window.show().map_err(|e| e.to_string())?;
    let _ = window.set_always_on_top(true);
    let _ = window.set_skip_taskbar(true);
    apply_tool_window_style(&window);
    restore_ticker_position(&window, x, y);
    update_prefs(app, |p| p.visible = true);
    Ok(())
}

fn capacity(window: &WebviewWindow) -> usize {
    window
        .current_monitor()
        .ok()
        .flatten()
        .map(|monitor| {
            let height = monitor.work_area().size.height as f64 / monitor.scale_factor();
            (((height - 8.0) / 38.0) as usize).max(1)
        })
        .unwrap_or(16)
}

struct ControlState(Mutex<Option<ControlServer>>);

fn stop_control(app: &AppHandle) {
    if let Some(state) = app.try_state::<ControlState>() {
        let server = state.0.lock().unwrap().take();
        if let Some(mut server) = server {
            server.shutdown();
        }
    }
}

fn stop_engine_once(app: &AppHandle) {
    stop_control(app);
    if !STOPPED.swap(true, Ordering::SeqCst) {
        tauri::async_runtime::block_on(app.state::<Engine>().stop());
    }
}

fn handle_menu_event(app: &AppHandle, event: MenuEvent) {
    match event.id().as_ref() {
        "show" => {
            let _ = show_main_window(app);
        }
        "settings" => {
            let _ = show_main_window(app);
            let _ = app.emit_to("main", OPEN_SETTINGS_EVENT, ());
        }
        "toggle_ticker" => {
            let was_visible = ticker(app)
                .and_then(|w| w.is_visible().map_err(|e| e.to_string()))
                .unwrap_or(false);
            let _ = set_ticker_visible_inner(app, !was_visible);
        }
        "ticker_toggle_style" => {
            update_prefs(app, |p| p.transparent = !p.transparent);
        }
        "ticker_hide" => {
            let _ = set_ticker_visible_inner(app, false);
        }
        "quit" => {
            QUITTING.store(true, Ordering::SeqCst);
            save_ticker_position(app);
            let handle = app.clone();
            tauri::async_runtime::spawn(async move {
                stop_control(&handle);
                if !STOPPED.swap(true, Ordering::SeqCst) {
                    handle.state::<Engine>().stop().await;
                }
                handle.exit(0);
            });
        }
        _ => {}
    }
}

struct TempUploadGuard(std::path::PathBuf);

impl Drop for TempUploadGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn parse_overwrite_header(headers: &tauri::http::HeaderMap) -> bool {
    headers
        .get("x-btc-overwrite")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
}

fn write_temp_model_upload(data_dir: &Path, bytes: &[u8]) -> Result<TempUploadGuard, String> {
    use std::io::Write;

    if bytes.is_empty() {
        return Err("模型包文件为空".into());
    }
    if bytes.len() > MAX_MODEL_UPLOAD_BYTES {
        return Err("模型包文件超过 64 MB 限制".into());
    }
    let dir = data_dir.join(".tmp-imports");
    fs::create_dir_all(&dir).map_err(|e| format!("无法创建临时导入目录: {e}"))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = MODEL_UPLOAD_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!(
        ".btcmodel-upload-{}-{}-{seq}.zip",
        std::process::id(),
        stamp
    ));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&path)
        .map_err(|e| format!("无法写入临时模型包: {e}"))?;
    let guard = TempUploadGuard(path);
    file.write_all(bytes)
        .and_then(|_| file.flush())
        .map_err(|e| format!("无法写入临时模型包: {e}"))?;
    drop(file);
    Ok(guard)
}

#[tauri::command]
async fn import_model_file(
    state: State<'_, Engine>,
    req: tauri::ipc::Request<'_>,
) -> Result<Value, String> {
    let overwrite = parse_overwrite_header(req.headers());
    let bytes = match req.body() {
        tauri::ipc::InvokeBody::Raw(raw) => {
            if raw.is_empty() {
                return Err("模型包文件为空".into());
            }
            if raw.len() > MAX_MODEL_UPLOAD_BYTES {
                return Err("模型包文件超过 64 MB 限制".into());
            }
            raw.clone()
        }
        tauri::ipc::InvokeBody::Json(_) => return Err("模型包上传格式无效".into()),
    };
    let data_dir = state.data.clone();
    let guard = tokio::task::spawn_blocking(move || write_temp_model_upload(&data_dir, &bytes))
        .await
        .map_err(|_| "写入临时模型包失败".to_owned())??;
    let path = guard.0.to_string_lossy().into_owned();
    let result = state
        .request(
            "import_model".to_owned(),
            json!({ "path": path, "overwrite": overwrite }),
        )
        .await;
    drop(guard);
    result
}

#[tauri::command]
async fn request(
    app: AppHandle,
    window: WebviewWindow,
    state: State<'_, Engine>,
    method: String,
    mut params: Value,
) -> Result<Value, String> {
    if method == "snapshot" {
        let mut frame = state.snapshot(window.label() == "ticker").await?;
        let bar = ticker(&app)?;
        frame["data"]["capacity"] = json!(capacity(&bar));
        frame["data"]["ticker"] = json!(bar.is_visible().unwrap_or(false));
        return Ok(frame);
    }
    if method == "add" {
        params["capacity"] = json!(capacity(&ticker(&app)?));
    }
    state.request(method, params).await
}

#[tauri::command]
fn get_ui_prefs(state: State<'_, PrefsState>) -> Value {
    state.0.lock().unwrap().to_client_json()
}

#[tauri::command]
fn set_ui_pref(app: AppHandle, key: String, value: Value) -> Result<Value, String> {
    match key.as_str() {
        "visible" => {
            let visible = value.as_bool().ok_or("无效的悬浮条显示参数")?;
            set_ticker_visible_inner(&app, visible)?;
            Ok(app.state::<PrefsState>().0.lock().unwrap().to_client_json())
        }
        "transparent" => {
            let transparent = value.as_bool().ok_or("无效的透明样式参数")?;
            Ok(update_prefs(&app, |p| p.transparent = transparent))
        }
        "theme" => {
            let mode = normalize_theme(value.as_str());
            let _ = set_app_theme(&app, &mode);
            Ok(update_prefs(&app, |p| p.theme = mode))
        }
        "colorScheme" => {
            let scheme = normalize_color_scheme(value.as_str());
            Ok(update_prefs(&app, |p| p.color_scheme = scheme))
        }
        _ => Err("未知界面设置项".into()),
    }
}

#[tauri::command]
fn resize_ticker(app: AppHandle, rows: usize) -> Result<(), String> {
    let window = ticker(&app)?;
    let height = (8 + 38 * rows.clamp(1, capacity(&window))) as f64;
    set_ticker_size(&window, height)?;
    if let (Some(monitor), Ok(pos)) = (
        window.current_monitor().ok().flatten(),
        window.outer_position(),
    ) {
        let work = monitor.work_area();
        let bottom = work.position.y + work.size.height as i32;
        let top = bottom - (height * monitor.scale_factor()).ceil() as i32;
        if pos.y > top {
            window
                .set_position(PhysicalPosition::new(pos.x, top))
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[tauri::command]
fn set_ticker(app: AppHandle, visible: bool) -> Result<(), String> {
    set_ticker_visible_inner(&app, visible)
}

#[tauri::command]
fn show_main(app: AppHandle) -> Result<(), String> {
    show_main_window(&app)
}

#[tauri::command]
fn show_ticker_context_menu(app: AppHandle) -> Result<(), String> {
    let window = ticker(&app)?;
    let transparent = app.state::<PrefsState>().0.lock().unwrap().transparent;
    let style_label = if transparent {
        "切换为不透明背景"
    } else {
        "切换为透明背景"
    };
    let style = MenuItemBuilder::with_id("ticker_toggle_style", style_label)
        .build(&app)
        .map_err(|e| e.to_string())?;
    let hide = MenuItemBuilder::with_id("ticker_hide", "隐藏悬浮条")
        .build(&app)
        .map_err(|e| e.to_string())?;
    let menu = MenuBuilder::new(&app)
        .item(&style)
        .item(&hide)
        .build()
        .map_err(|e| e.to_string())?;
    window.popup_menu(&menu).map_err(|e| e.to_string())
}

fn main() {
    let data = match runtime::resolve_default_data_dir() {
        Ok(data) => data,
        Err(error) => {
            eprintln!("BTC Select 启动失败: {error}");
            std::process::exit(1);
        }
    };
    if let Err(error) = fs::create_dir_all(&data) {
        eprintln!("BTC Select 启动失败: 无法创建数据目录: {error}");
        std::process::exit(1);
    }
    // Acquire the OS-held instance lock before Tauri or any data writes.
    let _instance_lock = match InstanceLock::acquire(&data) {
        Ok(lock) => lock,
        Err(error) => {
            eprintln!("BTC Select 启动失败: {error}");
            std::process::exit(1);
        }
    };

    let app = tauri::Builder::default()
        .on_menu_event(handle_menu_event)
        .setup(move |app| {
            let prefs = UiPrefs::load(&data);
            let initial_theme = prefs.theme.clone();
            let initial_visible = prefs.visible;
            let initial_x = prefs.x;
            let initial_y = prefs.y;

            app.manage(PrefsState(Mutex::new(prefs)));
            let handle = app.handle().clone();
            let engine = Engine::new(data.clone(), move |label, frame| {
                if let Err(error) = handle.emit_to(label, "btc-select:state", frame) {
                    eprintln!("无法向 {label} 发送状态更新: {error}");
                }
            });
            let status_engine = engine.clone();
            let control = ControlServer::start(
                ControlConfig::default(),
                &data,
                Arc::new(EngineDispatcher {
                    engine: engine.clone(),
                }),
                move || status_engine.status(),
            );
            let control = match control {
                Ok(server) => Some(server),
                Err(error) => {
                    eprintln!("本机接入服务未启动: {error}");
                    None
                }
            };
            app.manage(ControlState(Mutex::new(control)));
            app.manage(engine);

            // System tray: left-click toggles main window; right-click opens menu.
            let show_item = MenuItemBuilder::with_id("show", "显示主界面").build(app)?;
            let toggle_ticker =
                MenuItemBuilder::with_id("toggle_ticker", "显示/隐藏悬浮条").build(app)?;
            let settings_item = MenuItemBuilder::with_id("settings", "设置").build(app)?;
            let quit_item = MenuItemBuilder::with_id("quit", "退出").build(app)?;
            let tray_menu = MenuBuilder::new(app)
                .item(&show_item)
                .item(&toggle_ticker)
                .separator()
                .item(&settings_item)
                .item(&quit_item)
                .build()?;

            let mut tray_builder = TrayIconBuilder::new()
                .tooltip("BTC Select")
                .menu(&tray_menu)
                .show_menu_on_left_click(false)
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Ok(window) = main_window(app) {
                            let minimized = window.is_minimized().unwrap_or(false);
                            if window.is_visible().unwrap_or(false) && !minimized {
                                let _ = window.hide();
                            } else {
                                let _ = show_main_window(app);
                            }
                        }
                    }
                });
            if let Some(icon) = app.default_window_icon().cloned() {
                tray_builder = tray_builder.icon(icon);
            }
            let _tray = tray_builder.build(app)?;

            // Apply native titlebar theme before showing the main window to prevent flash.
            let _ = set_app_theme(app.handle(), &initial_theme);
            if let Ok(main) = main_window(app.handle()) {
                let _ = main.show();
                let _ = main.set_focus();
            }

            // Ticker window setup: disable native DWM shadow on Windows so transparent
            // and rounded corners render without a 1px white top border.
            let window = ticker(app.handle())?;
            let _ = window.set_always_on_top(true);
            #[cfg(target_os = "windows")]
            let _ = window.set_shadow(false);
            let _ = set_ticker_size(&window, 84.0);
            restore_ticker_position(&window, initial_x, initial_y);
            if initial_visible {
                let _ = window.show();
                let _ = window.set_skip_taskbar(true);
            }
            apply_tool_window_style(&window);

            let bar = window.clone();
            let last_capacity = AtomicUsize::new(capacity(&bar));
            window.on_window_event(move |event| match event {
                tauri::WindowEvent::Moved(_) => {
                    save_ticker_position(bar.app_handle());
                    let rows = capacity(&bar);
                    if rows != last_capacity.swap(rows, Ordering::Relaxed) {
                        let _ = bar.app_handle().emit("btc-select:capacity", rows);
                    }
                }
                tauri::WindowEvent::ScaleFactorChanged { .. } => {
                    let rows = capacity(&bar);
                    if rows != last_capacity.swap(rows, Ordering::Relaxed) {
                        let _ = bar.app_handle().emit("btc-select:capacity", rows);
                    }
                }
                _ => {}
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            request,
            import_model_file,
            get_ui_prefs,
            set_ui_pref,
            resize_ticker,
            set_ticker,
            show_main,
            show_ticker_context_menu
        ])
        .build(tauri::generate_context!())
        .expect("无法启动 BTC Select");
    app.run(|handle, event| match event {
        tauri::RunEvent::WindowEvent {
            label,
            event: tauri::WindowEvent::CloseRequested { api, .. },
            ..
        } => {
            if QUITTING.load(Ordering::SeqCst) {
                return;
            }
            if label == "main" {
                api.prevent_close();
                save_ticker_position(handle);
                if let Ok(main) = main_window(handle) {
                    let _ = main.hide();
                }
            } else if label == "ticker" {
                api.prevent_close();
                let _ = set_ticker_visible_inner(handle, false);
            }
        }
        tauri::RunEvent::Exit => {
            save_ticker_position(handle);
            stop_engine_once(handle);
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overwrite_header_and_temp_upload_lifecycle() {
        let mut headers = tauri::http::HeaderMap::new();
        assert!(!parse_overwrite_header(&headers));
        headers.insert("x-btc-overwrite", "false".parse().unwrap());
        assert!(!parse_overwrite_header(&headers));
        headers.insert("x-btc-overwrite", "true".parse().unwrap());
        assert!(parse_overwrite_header(&headers));

        let dir = std::env::temp_dir().join(format!(
            "btc-select-upload-test-{}-{}",
            std::process::id(),
            MODEL_UPLOAD_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        assert!(write_temp_model_upload(&dir, &[]).is_err());
        let oversized = vec![0u8; MAX_MODEL_UPLOAD_BYTES + 1];
        assert!(write_temp_model_upload(&dir, &oversized).is_err());

        let guard = write_temp_model_upload(&dir, b"PK\x03\x04test").unwrap();
        let temp_path = guard.0.clone();
        assert!(temp_path.is_file());
        assert_eq!(fs::read(&temp_path).unwrap(), b"PK\x03\x04test");
        drop(guard);
        assert!(!temp_path.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
