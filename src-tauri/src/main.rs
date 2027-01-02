#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use btc_select::{
    control::{ControlConfig, ControlServer},
    engine::Engine,
    indicator_import::{
        ensure_agent_grant, read_indicator_file, IndicatorBridge, IndicatorDispatcher,
    },
    instance::InstanceLock,
    logger, runtime,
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

const TICKER_WIDTH: f64 = 276.0;
const TICKER_ROW_HEIGHT: f64 = 24.0;
const TICKER_VERTICAL_PADDING: f64 = 4.0;
const PREFS_EVENT: &str = "btc-select:prefs";
const OPEN_SETTINGS_EVENT: &str = "btc-select:open-settings";

static QUITTING: AtomicBool = AtomicBool::new(false);
static STOPPED: AtomicBool = AtomicBool::new(false);
static TICKER_CSS_SCALE_BITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1.0_f64.to_bits());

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

fn set_ticker_size(window: &WebviewWindow, width: f64, height: f64) -> Result<(), String> {
    let size: Size = LogicalSize::new(width, height).into();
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

fn normalized_ticker_scale(scale: Option<f64>) -> f64 {
    scale
        .filter(|value| value.is_finite() && *value > 0.0)
        .map(|value| value.clamp(0.5, 4.0))
        .unwrap_or(1.0)
}

fn remember_ticker_scale(scale: Option<f64>) -> f64 {
    let normalized = normalized_ticker_scale(scale);
    TICKER_CSS_SCALE_BITS.store(normalized.to_bits(), Ordering::Relaxed);
    normalized
}

fn current_ticker_scale() -> f64 {
    f64::from_bits(TICKER_CSS_SCALE_BITS.load(Ordering::Relaxed))
}

fn capacity(window: &WebviewWindow, scale: f64) -> usize {
    let row_height = TICKER_ROW_HEIGHT * scale;
    let padding = TICKER_VERTICAL_PADDING * scale;
    window
        .current_monitor()
        .ok()
        .flatten()
        .map(|monitor| {
            let height = monitor.work_area().size.height as f64 / monitor.scale_factor();
            (((height - padding) / row_height) as usize).max(1)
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

#[tauri::command]
async fn pick_model_package(app: AppHandle) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;

    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut builder = app
        .dialog()
        .file()
        .set_title("选择 BTC Select 模型包")
        .add_filter("BTC Select 模型包", &["zip"]);
    if let Ok(window) = main_window(&app) {
        builder = builder.set_parent(&window);
    }
    builder.pick_file(move |picked| {
        let _ = tx.send(picked);
    });
    match rx.await.map_err(|_| "文件选择对话框已中断".to_owned())? {
        None => Ok(None),
        Some(file_path) => {
            let path = file_path
                .into_path()
                .map_err(|_| "无法读取所选文件的本地路径".to_owned())?;
            logger::info(
                "dialog",
                format!("picked model package: {}", path.display()),
            );
            Ok(Some(path.to_string_lossy().into_owned()))
        }
    }
}

#[tauri::command]
async fn pick_indicator_file(app: AppHandle) -> Result<Option<Value>, String> {
    use tauri_plugin_dialog::DialogExt;

    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut builder = app
        .dialog()
        .file()
        .set_title("选择主图 JSON 指标文件")
        .add_filter("JSON 指标文件", &["json"]);
    if let Ok(window) = main_window(&app) {
        builder = builder.set_parent(&window);
    }
    builder.pick_file(move |picked| {
        let _ = tx.send(picked);
    });
    let Some(file_path) = rx.await.map_err(|_| "文件选择对话框已中断".to_owned())? else {
        return Ok(None);
    };
    let path = file_path
        .into_path()
        .map_err(|_| "无法读取所选文件的本地路径".to_owned())?;
    logger::info(
        "dialog",
        format!("picked indicator file: {}", path.display()),
    );
    let (file_name, content) = tokio::task::spawn_blocking(move || read_indicator_file(&path))
        .await
        .map_err(|_| "读取指标文件任务已中断".to_owned())??;
    Ok(Some(json!({
        "file_name": file_name,
        "content": content,
    })))
}

#[tauri::command]
fn get_logs_info(state: State<'_, Engine>) -> Value {
    logger::init(&state.data).info_json()
}

#[tauri::command]
fn read_log_tail(
    state: State<'_, Engine>,
    name: String,
    lines: Option<usize>,
) -> Result<Value, String> {
    logger::init(&state.data).read_tail_json(&name, lines)
}

#[tauri::command]
fn clear_log(state: State<'_, Engine>, name: String) -> Result<(), String> {
    let result = logger::init(&state.data).clear(&name);
    if result.is_ok() {
        logger::info("logger", format!("cleared log: {name}.log"));
    }
    result
}

#[tauri::command]
fn open_logs_dir(state: State<'_, Engine>) -> Result<(), String> {
    let dir = logger::init(&state.data).dir();
    fs::create_dir_all(dir).map_err(|e| format!("无法创建日志目录: {e}"))?;
    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("explorer").arg(dir).spawn();
    #[cfg(target_os = "macos")]
    let status = std::process::Command::new("open").arg(dir).spawn();
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let status = std::process::Command::new("xdg-open").arg(dir).spawn();
    status
        .map(|_| ())
        .map_err(|e| format!("无法打开日志目录: {e}"))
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
        let scale = remember_ticker_scale(params.get("scale").and_then(Value::as_f64));
        frame["data"]["capacity"] = json!(capacity(&bar, scale));
        frame["data"]["ticker"] = json!(bar.is_visible().unwrap_or(false));
        return Ok(frame);
    }
    if matches!(method.as_str(), "add" | "set_ticker_symbol") {
        let scale = remember_ticker_scale(params.get("scale").and_then(Value::as_f64));
        if let Some(map) = params.as_object_mut() {
            map.remove("scale");
        }
        params["capacity"] = json!(capacity(&ticker(&app)?, scale));
    }
    let reply = state.request(method.clone(), params).await;
    if let Err(ref error) = reply {
        logger::warn("ipc", format!("{method} failed: {error}"));
    } else if matches!(
        method.as_str(),
        "import_model" | "export_model" | "delete_model" | "activate" | "deactivate"
    ) {
        logger::info("ipc", format!("{method} succeeded"));
    }
    reply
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
fn indicator_request_result(
    state: State<'_, Arc<IndicatorBridge>>,
    ack: Value,
) -> Result<(), String> {
    state.complete(&ack)
}

#[tauri::command]
fn resize_ticker(app: AppHandle, rows: usize, scale: Option<f64>) -> Result<(), String> {
    let window = ticker(&app)?;
    let scale = remember_ticker_scale(scale);
    let clamped_rows = rows.clamp(1, capacity(&window, scale));
    let height = (TICKER_VERTICAL_PADDING + TICKER_ROW_HEIGHT * clamped_rows as f64) * scale;
    set_ticker_size(&window, TICKER_WIDTH * scale, height)?;
    if let (Some(monitor), Ok(pos)) = (
        window.current_monitor().ok().flatten(),
        window.outer_position(),
    ) {
        let work = monitor.work_area();
        let bottom = work.position.y + work.size.height as i32;
        let factor = window
            .scale_factor()
            .unwrap_or_else(|_| monitor.scale_factor());
        let top = bottom - (height * factor).ceil() as i32;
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

    logger::init(&data);
    logger::install_panic_hook();
    logger::info(
        "app",
        format!(
            "BTC Select v{} starting ({} / {}), data_dir={}",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            data.display()
        ),
    );

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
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
                    logger::warn("ipc", format!("无法向 {label} 发送状态更新: {error}"));
                }
            });
            let status_engine = engine.clone();
            let indicator_bridge = Arc::new(IndicatorBridge::new(app.handle().clone()));
            if let Err(error) = ensure_agent_grant(&data) {
                logger::error("control", format!("无法准备指标授权: {error}"));
            }
            let control = ControlServer::start(
                ControlConfig::default(),
                &data,
                Arc::new(IndicatorDispatcher {
                    bridge: indicator_bridge.clone(),
                }),
                move || status_engine.status(),
            );
            let control = match control {
                Ok(server) => Some(server),
                Err(error) => {
                    logger::error("control", format!("本机接入服务未启动: {error}"));
                    None
                }
            };
            app.manage(ControlState(Mutex::new(control)));
            app.manage(indicator_bridge);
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
            let _ = set_ticker_size(
                &window,
                TICKER_WIDTH,
                TICKER_VERTICAL_PADDING + TICKER_ROW_HEIGHT * 2.0,
            );
            restore_ticker_position(&window, initial_x, initial_y);
            if initial_visible {
                let _ = window.show();
                let _ = window.set_skip_taskbar(true);
            }
            apply_tool_window_style(&window);

            let bar = window.clone();
            let last_capacity = AtomicUsize::new(capacity(&bar, current_ticker_scale()));
            window.on_window_event(move |event| match event {
                tauri::WindowEvent::Moved(_) => {
                    save_ticker_position(bar.app_handle());
                    let rows = capacity(&bar, current_ticker_scale());
                    if rows != last_capacity.swap(rows, Ordering::Relaxed) {
                        let _ = bar.app_handle().emit("btc-select:capacity", rows);
                    }
                }
                tauri::WindowEvent::ScaleFactorChanged { .. } => {
                    let rows = capacity(&bar, current_ticker_scale());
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
            pick_model_package,
            pick_indicator_file,
            get_logs_info,
            read_log_tail,
            clear_log,
            open_logs_dir,
            get_ui_prefs,
            set_ui_pref,
            indicator_request_result,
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
            logger::info("app", "BTC Select exiting");
            save_ticker_position(handle);
            stop_engine_once(handle);
        }
        _ => {}
    });
}
