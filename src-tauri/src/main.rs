#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

mod engine;
mod state;
use engine::Engine;
use serde_json::{json, Value};
use std::{fs, path::PathBuf};
use tauri::{AppHandle, Emitter, LogicalSize, Manager, PhysicalPosition, State, WebviewWindow};

fn ticker(app: &AppHandle) -> Result<WebviewWindow, String> {
    app.get_webview_window("ticker")
        .ok_or_else(|| "行情窗口不可用".into())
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
fn resize_ticker(app: AppHandle, rows: usize) -> Result<(), String> {
    let window = ticker(&app)?;
    let height = 8 + 38 * rows.clamp(1, capacity(&window));
    window
        .set_size(LogicalSize::new(435.0, height as f64))
        .map_err(|e| e.to_string())?;
    if let (Some(monitor), Ok(pos)) = (
        window.current_monitor().ok().flatten(),
        window.outer_position(),
    ) {
        let work = monitor.work_area();
        let bottom = work.position.y + work.size.height as i32;
        let top = bottom - (height as f64 * monitor.scale_factor()).ceil() as i32;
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
    let window = ticker(&app)?;
    if visible {
        window.show()
    } else {
        window.hide()
    }
    .map_err(|e| e.to_string())?;
    save_window(&app);
    Ok(())
}

#[tauri::command]
fn show_main(app: AppHandle) -> Result<(), String> {
    let window = app.get_webview_window("main").ok_or("主窗口不可用")?;
    window
        .show()
        .and_then(|_| window.unminimize())
        .and_then(|_| window.set_focus())
        .map_err(|e| e.to_string())
}

fn save_window(app: &AppHandle) {
    if let Ok(window) = ticker(app) {
        if let Ok(p) = window.outer_position() {
            let value = json!({"x":p.x,"y":p.y,"visible":window.is_visible().unwrap_or(true)});
            let _ = fs::write(
                app.state::<Engine>().data.join("window.json"),
                value.to_string(),
            );
        }
    }
}

fn main() {
    let app = tauri::Builder::default()
        .setup(|app| {
            let data = std::env::var_os("BTC_SELECT_DATA")
                .map(PathBuf::from)
                .unwrap_or(app.path().app_local_data_dir()?);
            fs::create_dir_all(&data)?;
            let prefs: Value = fs::read(data.join("window.json"))
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or_default();
            let handle = app.handle().clone();
            app.manage(Engine::new(data, move |label, frame| {
                if let Err(error) = handle.emit_to(label, "btc-select:state", frame) {
                    eprintln!("无法向 {label} 发送状态更新: {error}");
                }
            }));
            let window = ticker(app.handle())?;
            let x = prefs["x"].as_i64().unwrap_or(40) as i32;
            let y = prefs["y"].as_i64().unwrap_or(40) as i32;
            if window.monitor_from_point(x as f64, y as f64)?.is_some() {
                window.set_position(PhysicalPosition::new(x, y))?;
            }
            if prefs["visible"].as_bool().unwrap_or(true) {
                window.show()?;
            }
            let bar = window.clone();
            let last_capacity = std::sync::atomic::AtomicUsize::new(capacity(&bar));
            window.on_window_event(move |event| {
                if matches!(
                    event,
                    tauri::WindowEvent::Moved(_) | tauri::WindowEvent::ScaleFactorChanged { .. }
                ) {
                    let rows = capacity(&bar);
                    if rows != last_capacity.swap(rows, std::sync::atomic::Ordering::Relaxed) {
                        let _ = bar.app_handle().emit("btc-select:capacity", rows);
                    }
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            request,
            resize_ticker,
            set_ticker,
            show_main
        ])
        .build(tauri::generate_context!())
        .expect("无法启动 BTC Select");
    app.run(|handle, event| {
        if let tauri::RunEvent::WindowEvent {
            label,
            event: tauri::WindowEvent::CloseRequested { .. },
            ..
        } = event
        {
            if label == "main" {
                save_window(handle);
                tauri::async_runtime::block_on(handle.state::<Engine>().stop());
                handle.exit(0);
            }
        }
    });
}
