use crate::state::Cache;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{mpsc, oneshot, watch},
    time::{sleep, timeout},
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_PENDING: usize = 32;
const DISCONNECTED: &str = "行情服务已断开，正在重新连接";
type Reply = Result<Value, String>;
type Pending = Mutex<HashMap<u64, oneshot::Sender<Reply>>>;
type Status = Option<Result<Arc<Session>, String>>;
type Emit = dyn Fn(&str, &Value) + Send + Sync;

struct Request {
    method: String,
    params: Value,
    answer: oneshot::Sender<Reply>,
}

struct Session {
    outgoing: mpsc::Sender<Request>,
    cache: Mutex<Cache>,
}

#[derive(Clone)]
pub struct Engine {
    pub data: PathBuf,
    status: watch::Receiver<Status>,
    shutdown: watch::Sender<bool>,
}

fn start(data: &Path) -> Result<Child, String> {
    let override_dir = std::env::var_os("BTC_SELECT_ENGINE")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let root = crate::runtime::locate_engine_root(
        override_dir.as_deref(),
        Path::new(env!("CARGO_MANIFEST_DIR")),
    )?;
    let python = crate::runtime::locate_python(&root)?;
    let mut command = Command::new(&python);
    command
        .args(["-u", "-m", "btc_select.app"])
        .arg(data)
        .current_dir(&root)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(0x08000000);
    command
        .spawn()
        .map_err(|e| format!("无法启动 Python 运行环境 {}: {e}", python.display()))
}

async fn read_stderr(stderr: tokio::process::ChildStderr) {
    let mut lines = BufReader::new(stderr).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        crate::logger::engine_stderr_line(&line);
    }
}

// Only the bytes of a single frame are serialized. No mutex spans a pipe
// operation, and the reader continues to run under stdin backpressure.
async fn write_commands(
    mut input: ChildStdin,
    mut queue: mpsc::Receiver<Request>,
    pending: &Pending,
) -> Result<(), String> {
    let mut id = 0u64;
    while let Some(req) = queue.recv().await {
        if req.answer.is_closed() {
            continue;
        }
        id += 1;
        {
            let mut calls = pending.lock().unwrap();
            calls.retain(|_, caller| !caller.is_closed());
            let bulk = matches!(
                req.method.as_str(),
                "candles" | "signal_page" | "model_report" | "model_metrics"
            );
            let limit = if bulk { MAX_PENDING - 4 } else { MAX_PENDING };
            if calls.len() >= limit {
                let _ = req.answer.send(Err("请求过多，请稍后重试".into()));
                continue;
            }
            calls.insert(id, req.answer);
        }
        let msg = json!({"id":id, "method":req.method, "params":req.params});
        let mut bytes = serde_json::to_vec(&msg).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        input.write_all(&bytes).await.map_err(|e| e.to_string())?;
    }
    Err(DISCONNECTED.into())
}

async fn read_frames(
    output: ChildStdout,
    session: Arc<Session>,
    status: &watch::Sender<Status>,
    pending: &Pending,
    emit: &Emit,
) -> Result<(), String> {
    let mut lines = BufReader::new(output).lines();
    loop {
        // The worker sends an idle heartbeat. A single slow request timing out
        // must not tear down a healthy feed or the user's training processes.
        let line = timeout(REQUEST_TIMEOUT, lines.next_line())
            .await
            .map_err(|_| "行情服务心跳超时，正在重连")?
            .map_err(|e| e.to_string())?
            .ok_or(DISCONNECTED)?;
        let mut frame: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if let Some(id) = frame["id"].as_u64() {
            let sender = pending.lock().unwrap().remove(&id);
            if let Some(sender) = sender {
                let reply = match frame["error"].as_str() {
                    Some(error) => Err(error.to_owned()),
                    None => Ok(frame["result"].take()),
                };
                let _ = sender.send(reply);
            }
            continue;
        }
        let initial = match frame["event"].as_str() {
            Some("initial") => true,
            Some("patch") => false,
            Some("heartbeat") => {
                pending
                    .lock()
                    .unwrap()
                    .retain(|_, sender| !sender.is_closed());
                continue;
            }
            _ => return Err("收到无效的行情服务消息".into()),
        };
        let fields = frame["data"].as_object().ok_or("行情状态格式错误")?;
        let (main, ticker) = session.cache.lock().unwrap().apply(initial, fields);
        if initial {
            status.send_replace(Some(Ok(session.clone())));
        }
        emit("main", &main);
        if let Some(ticker) = ticker {
            emit("ticker", &ticker);
        }
    }
}

async fn run_session(
    child: &mut Child,
    generation: u64,
    status: &watch::Sender<Status>,
    stop: &mut watch::Receiver<bool>,
    emit: &Emit,
) -> Result<(), String> {
    if let Some(stderr) = child.stderr.take() {
        tauri::async_runtime::spawn(read_stderr(stderr));
    }
    let (outgoing, queue) = mpsc::channel(MAX_PENDING);
    let mut cache = Cache::default();
    cache.generation = generation;
    let session = Arc::new(Session {
        outgoing,
        cache: Mutex::new(cache),
    });
    // Dropping these per-process senders fails all old calls. A restarted
    // process never receives/replays an unacknowledged mutation.
    let pending = Pending::default();
    tokio::select! {
        _ = stop.changed() => Ok(()),
        result = write_commands(child.stdin.take().unwrap(), queue, &pending) => result,
        result = read_frames(child.stdout.take().unwrap(), session, status, &pending, emit) => result,
    }
}

async fn supervise(
    data: PathBuf,
    status: watch::Sender<Status>,
    mut stop: watch::Receiver<bool>,
    emit: impl Fn(&str, &Value) + Send + Sync + 'static,
) {
    let mut generation = 0;
    let mut retry = 1;
    while !*stop.borrow() {
        generation += 1;
        crate::logger::info(
            "engine",
            format!("starting Python engine (gen={generation})"),
        );
        let error = match start(&data) {
            Ok(mut child) => {
                let result = run_session(&mut child, generation, &status, &mut stop, &emit).await;
                if result.is_ok() {
                    crate::logger::info(
                        "engine",
                        format!("stopping Python engine (gen={generation})"),
                    );
                    if timeout(Duration::from_secs(3), child.wait()).await.is_err() {
                        let _ = child.kill().await;
                    }
                    break;
                }
                let _ = child.kill().await;
                result.unwrap_err()
            }
            Err(error) => error,
        };
        crate::logger::error(
            "engine",
            format!(
                "Python engine exited/disconnected (gen={generation}): {error}; retry in {retry}s"
            ),
        );
        if matches!(*status.borrow(), Some(Ok(_))) {
            retry = 1;
        }
        status.send_replace(Some(Err(error.clone())));
        let event = json!({"generation":generation,"error":error});
        emit("main", &event);
        emit("ticker", &event);
        tokio::select! {
            _ = stop.changed() => break,
            _ = sleep(Duration::from_secs(retry)) => retry = (retry * 2).min(15),
        }
    }
}

impl Engine {
    pub fn new(data: PathBuf, emit: impl Fn(&str, &Value) + Send + Sync + 'static) -> Self {
        let (tx, status) = watch::channel(None);
        let (shutdown, stop) = watch::channel(false);
        tauri::async_runtime::spawn(supervise(data.clone(), tx, stop, emit));
        Self {
            data,
            status,
            shutdown,
        }
    }

    async fn session(&self) -> Result<Arc<Session>, String> {
        let mut status = self.status.clone();
        let ready = status
            .wait_for(Option::is_some)
            .await
            .map_err(|_| DISCONNECTED)?;
        ready.as_ref().unwrap().clone()
    }

    pub async fn snapshot(&self, ticker: bool) -> Reply {
        let session = timeout(REQUEST_TIMEOUT, self.session())
            .await
            .map_err(|_| "行情服务启动超时")??;
        let result = session.cache.lock().unwrap().snapshot(ticker);
        Ok(result)
    }

    pub async fn request(&self, method: String, params: Value) -> Reply {
        timeout(REQUEST_TIMEOUT, async {
            let session = self.session().await?;
            let (answer, reply) = oneshot::channel();
            session
                .outgoing
                .try_send(Request {
                    method,
                    params,
                    answer,
                })
                .map_err(|e| match e {
                    mpsc::error::TrySendError::Full(_) => "请求过多，请稍后重试",
                    mpsc::error::TrySendError::Closed(_) => DISCONNECTED,
                })?;
            reply.await.map_err(|_| DISCONNECTED)?
        })
        .await
        .map_err(|_| "请求超时，请检查当前状态".to_owned())?
    }

    pub async fn stop(&self) {
        self.shutdown.send_replace(true);
        let _ = timeout(Duration::from_secs(5), self.shutdown.closed()).await;
    }

    /// Current Python engine connection state for endpoint discovery.
    pub fn status(&self) -> &'static str {
        let state = self.status.borrow();
        match &*state {
            None => "starting",
            Some(Ok(_)) => "running",
            Some(Err(_)) => "error",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stub(program: &str) -> Child {
        let engine_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine");
        let python = crate::runtime::locate_python(&engine_root).unwrap_or_else(|_| {
            #[cfg(windows)]
            {
                PathBuf::from("python")
            }
            #[cfg(not(windows))]
            {
                PathBuf::from("python3")
            }
        });
        Command::new(python)
            .args(["-u", "-c", program])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap()
    }

    async fn ready(status: &mut watch::Receiver<Status>) -> Arc<Session> {
        timeout(Duration::from_secs(3), status.wait_for(Option::is_some))
            .await
            .unwrap()
            .unwrap()
            .as_ref()
            .unwrap()
            .as_ref()
            .unwrap()
            .clone()
    }

    async fn send(session: &Session, method: &str) -> oneshot::Receiver<Reply> {
        let (answer, receiver) = oneshot::channel();
        session
            .outgoing
            .send(Request {
                method: method.into(),
                params: json!({}),
                answer,
            })
            .await
            .unwrap();
        receiver
    }

    #[test]
    fn out_of_order_replies_do_not_delay_other_calls_or_state() {
        tauri::async_runtime::block_on(async {
            let mut child = stub(
                r#"
import sys,json
def emit(**message): print(json.dumps(message),flush=True)
emit(event="initial", data={"watchlist":["BTC"],"quotes":{"BTC":1}})
a=json.loads(sys.stdin.readline())
b=json.loads(sys.stdin.readline())
emit(id=b["id"], result="fast")
emit(event="patch",data={"quotes":{"BTC":2}})
release=json.loads(sys.stdin.readline())
emit(id=a["id"], result="slow")
emit(id=release["id"], result="released")
for line in sys.stdin:
    msg=json.loads(line)
    emit(id=msg["id"],result=msg["method"])
"#,
            );
            let (tx, mut status) = watch::channel(None);
            let (shutdown, mut stop) = watch::channel(false);
            let (events, mut event_rx) = mpsc::unbounded_channel();
            let task = tauri::async_runtime::spawn(async move {
                let result = run_session(&mut child, 7, &tx, &mut stop, &move |window, frame| {
                    let _ = events.send((window.to_owned(), frame.clone()));
                })
                .await;
                let _ = child.kill().await;
                result
            });
            let session = ready(&mut status).await;
            let mut slow = send(&session, "slow").await;
            let fast = send(&session, "fast").await;
            assert_eq!(
                timeout(Duration::from_secs(2), fast)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap(),
                json!("fast")
            );
            loop {
                let (window, frame) = timeout(Duration::from_secs(2), event_rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
                if window == "ticker" && frame["revision"] == 2 {
                    assert_eq!(frame["data"]["quotes"]["BTC"], 2);
                    break;
                }
            }
            // A timed-out receiver releases its slot. Its late response cannot
            // be mistaken for the next request and does not restart the child.
            assert!(timeout(Duration::from_millis(10), &mut slow).await.is_err());
            drop(slow);
            let release = send(&session, "release").await;
            assert_eq!(
                timeout(Duration::from_secs(2), release)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap(),
                json!("released")
            );
            let later = send(&session, "later").await;
            assert_eq!(
                timeout(Duration::from_secs(2), later)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap(),
                json!("later")
            );
            assert_eq!(
                session.cache.lock().unwrap().snapshot(true)["data"]["quotes"]["BTC"],
                2
            );
            shutdown.send_replace(true);
            assert!(timeout(Duration::from_secs(2), task)
                .await
                .unwrap()
                .unwrap()
                .is_ok());
        });
    }

    #[test]
    fn process_exit_fails_outstanding_requests() {
        tauri::async_runtime::block_on(async {
            let mut child = stub(
                r#"
import sys,json
print(json.dumps({"event":"initial","data":{"watchlist":[]}}),flush=True)
sys.stdin.readline()
"#,
            );
            let (tx, mut status) = watch::channel(None);
            let (_shutdown, mut stop) = watch::channel(false);
            let task = tauri::async_runtime::spawn(async move {
                run_session(&mut child, 1, &tx, &mut stop, &|_, _| {}).await
            });
            let session = ready(&mut status).await;
            let outstanding = send(&session, "exit").await;
            assert!(timeout(Duration::from_secs(2), outstanding)
                .await
                .unwrap()
                .is_err());
            assert!(task.await.unwrap().is_err());
        });
    }

    #[test]
    fn python_protocol_sends_quotes_and_controls_during_a_slow_read() {
        // Exercise the actual Python dispatcher over OS pipes, without market
        // access or Freqtrade. The chart cannot finish until a control arrives.
        tauri::async_runtime::block_on(async {
            let mut child = stub(
                r#"
import asyncio, sys
sys.path.insert(0, '../engine')
from btc_select.runtime.ipc import serve_commands
class App:
    changed = asyncio.Event()
    state = {"watchlist":["BTC"],"quotes":{},"data":{}}
    release = asyncio.Event()
    def changes(self, initial=False):
        self.changed.clear()
        result, self.state = self.state, {}
        return result
    async def handle(self, method, params):
        if method == 'candles':
            self.state = {"quotes": {params["symbol"]: {"price": 100}}}
            self.changed.set()
            await self.release.wait()
            return []
        if method == 'threshold':
            self.state = {"data":{"BTC":{"status":"syncing"}}}
            self.release.set()
            return None
        raise AssertionError(method)
asyncio.run(serve_commands(App(), sys.stdin, sys.stdout))
"#,
            );
            let (tx, status) = watch::channel(None);
            let (shutdown, mut stop) = watch::channel(false);
            let (events, mut prices) = mpsc::unbounded_channel();
            let task = tauri::async_runtime::spawn(async move {
                let result = run_session(&mut child, 1, &tx, &mut stop, &move |window, frame| {
                    if window == "ticker" && frame["data"]["quotes"]["BTC"]["price"] == 100 {
                        let _ = events.send(());
                    }
                })
                .await;
                let _ = child.wait().await;
                result
            });
            let engine = Engine {
                data: PathBuf::new(),
                status,
                shutdown,
            };
            let control = async {
                prices.recv().await.unwrap();
                assert_eq!(
                    engine.snapshot(true).await.unwrap()["data"]["quotes"]["BTC"]["price"],
                    100
                );
                let result = engine
                    .request("threshold".into(), json!({"value":55}))
                    .await;
                assert_eq!(result.unwrap(), Value::Null);
                let main = engine.snapshot(false).await.unwrap();
                assert_eq!(main["data"]["data"]["BTC"]["status"], "syncing");
                assert!(engine.snapshot(true).await.unwrap()["data"]
                    .get("data")
                    .is_none());
            };
            timeout(Duration::from_secs(5), async {
                let chart = engine.request("candles".into(), json!({"symbol":"BTC"}));
                let (data, ()) = tokio::join!(chart, control);
                assert_eq!(data.unwrap(), json!([]));
                engine.stop().await;
                assert!(task.await.unwrap().is_ok());
            })
            .await
            .unwrap();
        });
    }
}
