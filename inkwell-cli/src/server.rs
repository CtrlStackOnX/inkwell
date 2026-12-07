//! OpenAI-compatible HTTP/1.1 + SSE inference server (`inkwell serve`).

use crate::chat_template::{
    encode_chat_prompt_with_tools, parse_effort, ChatMessage, ToolCall, ToolSpec,
};
use crate::engine::{Engine, GenChunk, GenParams, GenStats};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static STOP_SERVER: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_sigint(_sig: libc::c_int) {
    STOP_SERVER.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_sigint_handler() -> libc::sighandler_t {
    STOP_SERVER.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_sigint as *const () as libc::sighandler_t,
        )
    }
}

#[cfg(unix)]
fn restore_sigint_handler(prev: libc::sighandler_t) {
    unsafe {
        let _ = libc::signal(libc::SIGINT, prev);
    }
}

/// Server launch configuration.
#[derive(Debug, Clone)]
pub struct ServeOpts {
    /// Model directory or `.gguf` file.
    pub model: String,
    /// Bind host (default `127.0.0.1`).
    pub host: String,
    /// Bind port (default `8080`).
    pub port: u16,
    /// Maximum context window.
    pub ctx: usize,
    /// Default reasoning effort when a request omits `reasoning_effort`.
    pub default_effort: String,
}

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Requests queued behind the single inference worker.
const MAX_PENDING_JOBS: usize = 64;

/// Concurrent connection cap; extra connections get a retryable 503.
const MAX_ACTIVE_CONNS: u64 = 256;

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn next_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_secs())
}

enum PromptInput {
    Chat {
        messages: Vec<ChatMessage>,
        tools: Vec<ToolSpec>,
        effort: f32,
    },
    Raw(String),
    Tokenize(String),
}

enum JobEvent {
    Chunk(GenChunk),
    Tokens(Vec<u32>),
    Done(GenStats),
    /// Terminal engine failure plus the HTTP status it must surface as:
    /// 400 for client input errors, 500 for internal decode/engine errors,
    /// 503 when the engine is shutting down or aborting.
    Err {
        /// HTTP status the client should see.
        status: u16,
        /// Machine-readable `error.code` for the response body.
        code: &'static str,
        /// Human-readable failure detail.
        message: String,
    },
}

/// HTTP status for an engine error: prompt-length overflow and rejected prompts
/// are client errors, anything else is an internal engine failure.
fn engine_error_status(message: &str) -> u16 {
    if message.contains("exceeds max_ctx") || message.contains("prompt cannot be empty") {
        400
    } else {
        500
    }
}

/// `error.code` that pairs with a failed generation.
fn engine_error_code(status: u16, message: &str) -> &'static str {
    match status {
        400 if message.contains("exceeds max_ctx") => "context_length_exceeded",
        400 => "invalid_request",
        _ => "internal_error",
    }
}

fn job_error(message: String) -> JobEvent {
    let status = engine_error_status(&message);
    let code = engine_error_code(status, &message);
    JobEvent::Err {
        status,
        code,
        message,
    }
}

struct InferJob {
    prompt: PromptInput,
    params: GenParams,
    /// Flipped by the connection thread as soon as the client is gone, so the
    /// engine stops prefilling/decoding instead of burning GPU time on a dead socket.
    cancel: Arc<AtomicBool>,
    reply: Sender<JobEvent>,
}

struct ServerInfo {
    model_id: String,
    max_ctx: usize,
    default_effort: String,
    created: u64,
    jobs: SyncSender<InferJob>,
    active_conns: AtomicU64,
}

/// Start the OpenAI-compatible HTTP server, loading the model and returning the
/// warm [`Engine`] when stopped via Ctrl+C so the caller can switch modes without reloading.
pub fn run_server(opts: &ServeOpts) -> Result<Engine, String> {
    let _ = parse_effort(Some(&opts.default_effort))?;
    eprintln!(
        "inkwell serve: loading {} (ctx={})...",
        opts.model, opts.ctx
    );
    let mut engine = Engine::load(&opts.model, opts.ctx)?;
    run_server_with_engine(&mut engine, opts)?;
    Ok(engine)
}

/// Serve OpenAI-compatible HTTP/SSE requests using an already-loaded [`Engine`].
/// Stops cleanly on Ctrl+C (`SIGINT`), leaving the engine warm in VRAM.
pub fn run_server_with_engine(engine: &mut Engine, opts: &ServeOpts) -> Result<(), String> {
    let _ = parse_effort(Some(&opts.default_effort))?;
    let model_id = engine.model_id().to_owned();
    let max_ctx = engine.max_ctx();

    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to configure listener: {e}"))?;
    log_listening(&listener, &model_id, max_ctx)?;

    #[cfg(unix)]
    let prev_sig = install_sigint_handler();

    let (job_tx, job_rx) = mpsc::sync_channel::<InferJob>(MAX_PENDING_JOBS);
    let info = Arc::new(ServerInfo {
        model_id: model_id.clone(),
        max_ctx,
        default_effort: opts.default_effort.clone(),
        created: unix_secs(),
        jobs: job_tx,
        active_conns: AtomicU64::new(0),
    });

    let accept_info = Arc::clone(&info);
    let accept_handle = std::thread::spawn(move || {
        while !STOP_SERVER.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    // Linux does not inherit O_NONBLOCK from the listener; be explicit.
                    let _ = stream.set_nonblocking(false);
                    let prev = accept_info.active_conns.fetch_add(1, Ordering::Relaxed);
                    if prev >= MAX_ACTIVE_CONNS {
                        accept_info.active_conns.fetch_sub(1, Ordering::Relaxed);
                        // Answer instead of dropping the socket so the client can retry.
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                        let _ = write_error(
                            &mut stream,
                            503,
                            "service_unavailable",
                            "too many active connections",
                        );
                        drop(stream);
                        continue;
                    }
                    let st = Arc::clone(&accept_info);
                    std::thread::spawn(move || {
                        let _ = handle_conn(stream, &st);
                        st.active_conns.fetch_sub(1, Ordering::Relaxed);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    // Short idle sleep: long sleeps here add ~half of the
                    // accept latency to every first request.
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    while !STOP_SERVER.load(Ordering::Relaxed) {
        match job_rx.recv_timeout(Duration::from_millis(10)) {
            Ok(job) => {
                let ids = match &job.prompt {
                    PromptInput::Chat {
                        messages,
                        tools,
                        effort,
                    } => {
                        match encode_chat_prompt_with_tools(
                            engine.tokenizer(),
                            messages,
                            tools,
                            *effort,
                        ) {
                            Ok(ids) => ids,
                            Err(e) => {
                                let _ = job.reply.send(JobEvent::Err {
                                    status: 400,
                                    code: "invalid_request",
                                    message: e,
                                });
                                continue;
                            }
                        }
                    }
                    PromptInput::Raw(s) => engine.tokenizer().encode(s),
                    PromptInput::Tokenize(s) => {
                        let ids = engine.tokenizer().encode(s);
                        let _ = job.reply.send(JobEvent::Tokens(ids));
                        continue;
                    }
                };
                let reply = job.reply;
                let cancel = Arc::clone(&job.cancel);
                match engine.generate(&ids, &job.params, &cancel, |chunk| {
                    !STOP_SERVER.load(Ordering::Relaxed)
                        && !cancel.load(Ordering::Relaxed)
                        && reply.send(JobEvent::Chunk(chunk)).is_ok()
                }) {
                    Ok(stats) => {
                        let _ = reply.send(JobEvent::Done(stats));
                    }
                    Err(e) => {
                        let _ = reply.send(job_error(e));
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    drop(info);
    let _ = accept_handle.join();
    #[cfg(unix)]
    restore_sigint_handler(prev_sig);
    eprintln!("\ninkwell server stopped.");
    Ok(())
}

/// Print the startup banner with the address that was actually bound, so
/// `--port 0` reports the OS-assigned ephemeral port instead of `:0`.
fn log_listening(listener: &TcpListener, model_id: &str, max_ctx: usize) -> Result<(), String> {
    let bound = listener
        .local_addr()
        .map_err(|e| format!("failed to read bound address: {e}"))?;
    eprintln!(
        "\ninkwell server listening on http://{bound}\n  model:     {model_id}\n  max_ctx:   {max_ctx}\n  endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions\n"
    );
    Ok(())
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    limit: usize,
    out: &mut String,
) -> Result<usize, String> {
    out.clear();
    let n = reader
        .by_ref()
        .take((limit + 1) as u64)
        .read_line(out)
        .map_err(|e| e.to_string())?;
    if n > limit {
        return Err("line exceeds length limit".to_owned());
    }
    Ok(n)
}

fn parse_chunk_size(line: &str) -> Result<usize, String> {
    let without_lf = line
        .strip_suffix('\n')
        .ok_or_else(|| "truncated chunk-size line".to_owned())?;
    let line = without_lf.strip_suffix('\r').unwrap_or(without_lf);
    let size = line.split(';').next().unwrap_or("").trim();
    if size.is_empty() || !size.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("malformed chunk size".to_owned());
    }
    usize::from_str_radix(size, 16).map_err(|_| "malformed chunk size".to_owned())
}

fn discard_chunk_trailers<R: BufRead>(reader: &mut R) -> Result<(), String> {
    let mut trailer_bytes = 0usize;
    for _ in 0..128 {
        let mut line = String::new();
        let n = read_line_bounded(reader, 8192, &mut line)?;
        if n == 0 {
            return Err("truncated chunk trailers".to_owned());
        }
        if line == "\r\n" || line == "\n" {
            return Ok(());
        }
        if !line.ends_with('\n') {
            return Err("truncated chunk trailers".to_owned());
        }
        trailer_bytes += n;
        if trailer_bytes > 64 * 1024 {
            return Err("chunk trailers exceed 64 KiB".to_owned());
        }
    }
    Err("too many chunk trailers".to_owned())
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    const MAX_BODY: usize = 16 * 1024 * 1024;
    let mut body = Vec::new();
    loop {
        let mut line = String::new();
        if read_line_bounded(reader, 8192, &mut line)? == 0 {
            return Err("truncated chunk-size line".to_owned());
        }
        let size = parse_chunk_size(&line)?;
        if size == 0 {
            discard_chunk_trailers(reader)?;
            return Ok(body);
        }
        if size > MAX_BODY - body.len() {
            return Err("request body exceeds 16 MiB".to_owned());
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader
            .read_exact(&mut body[start..])
            .map_err(|_| "truncated chunk data".to_owned())?;
        let mut ending = [0u8; 2];
        reader
            .read_exact(&mut ending)
            .map_err(|_| "truncated chunk terminator".to_owned())?;
        if ending != *b"\r\n" {
            return Err("malformed chunk terminator".to_owned());
        }
    }
}

fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = read_line_bounded(&mut reader, 8192, &mut req_line)?;
    if n == 0 {
        return Err("empty request".to_owned());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/").to_owned();

    let mut content_len: Option<usize> = None;
    let mut chunked = false;
    let mut header_bytes = 0usize;
    let mut terminated = false;
    for _ in 0..128 {
        let mut hline = String::new();
        let hn = read_line_bounded(&mut reader, 8192, &mut hline)?;
        if hn == 0 || hline == "\r\n" || hline == "\n" {
            terminated = true;
            break;
        }
        header_bytes += hn;
        if header_bytes > 64 * 1024 {
            return Err("headers exceed 64 KiB".to_owned());
        }
        // A header line without a colon is malformed: reject it with 400 rather
        // than ignoring it, which would leave the client guessing why the
        // request behaved differently than it asked for.
        let Some((k, v)) = hline.split_once(':') else {
            return Err(format!(
                "malformed header line (missing ':'): {}",
                hline.trim()
            ));
        };
        let name = k.trim();
        let value = v.trim();
        if name.is_empty() {
            return Err("malformed header line (empty field name)".to_owned());
        }
        if name.eq_ignore_ascii_case("content-length") {
            if content_len.is_some() {
                return Err("duplicate content-length header".to_owned());
            }
            content_len = Some(
                value
                    .parse()
                    .map_err(|_| "invalid content-length header".to_owned())?,
            );
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if chunked {
                return Err("duplicate transfer-encoding header".to_owned());
            }
            let codings: Vec<&str> = value.split(',').map(str::trim).collect();
            if codings.len() != 1 || !codings[0].eq_ignore_ascii_case("chunked") {
                return Err("unsupported transfer-encoding".to_owned());
            }
            chunked = true;
        }
    }
    if !terminated {
        return Err("too many headers or missing header terminator".to_owned());
    }
    if chunked && content_len.is_some() {
        return Err("content-length with chunked transfer-encoding".to_owned());
    }

    if chunked {
        let body = read_chunked_body(&mut reader)?;
        return Ok(HttpRequest { method, path, body });
    }

    let content_len = content_len.unwrap_or(0);
    if content_len > 16 * 1024 * 1024 {
        return Err("request body exceeds 16 MiB".to_owned());
    }
    let mut body = Vec::new();
    if content_len > 0 {
        let got = reader
            .by_ref()
            .take(content_len as u64)
            .read_to_end(&mut body)
            .map_err(|e| e.to_string())?;
        if got != content_len {
            return Err("request body truncated".to_owned());
        }
    }
    Ok(HttpRequest { method, path, body })
}

/// Headers every response carries, so browser clients and `curl` agree.
const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

/// Write the status line plus CORS / connection headers and any route-specific
/// `extra` headers. `503` responses always advertise a retry delay.
fn write_head(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    extra: &str,
) -> Result<(), String> {
    let retry = if status == 503 {
        "Retry-After: 1\r\n"
    } else {
        ""
    };
    let head = format!("HTTP/1.1 {status} {reason}\r\n{extra}{retry}{CORS}Connection: close\r\n\r\n");
    stream
        .write_all(head.as_bytes())
        .map_err(|e| e.to_string())
}

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    val: &Value,
) -> Result<(), String> {
    write_json_with_headers(stream, status, reason, val, "")
}

/// JSON response body plus route-specific headers (e.g. `Allow` on a 405).
fn write_json_with_headers(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    val: &Value,
    headers: &str,
) -> Result<(), String> {
    let payload = serde_json::to_vec(val).map_err(|e| e.to_string())?;
    write_head(
        stream,
        status,
        reason,
        &format!(
            "{headers}Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ),
    )?;
    stream.write_all(&payload).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

/// `error.type` that matches the HTTP status class.
fn error_type(status: u16) -> &'static str {
    match status {
        400 | 405 => "invalid_request_error",
        404 => "not_found_error",
        _ => "server_error",
    }
}

/// OpenAI-compatible error envelope (`code` is a string, `type` follows the status).
fn error_payload(status: u16, code: &str, message: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": error_type(status),
            "code": code,
        }
    })
}

/// HTTP reason phrase for the statuses this server emits.
fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

/// Write an OpenAI-style error response.
fn write_error(
    stream: &mut TcpStream,
    status: u16,
    code: &str,
    message: &str,
) -> Result<(), String> {
    write_error_with_headers(stream, status, code, message, "")
}

/// Write an OpenAI-style error response plus route-specific headers (e.g. `Allow`).
fn write_error_with_headers(
    stream: &mut TcpStream,
    status: u16,
    code: &str,
    message: &str,
    headers: &str,
) -> Result<(), String> {
    write_json_with_headers(
        stream,
        status,
        reason_phrase(status),
        &error_payload(status, code, message),
        headers,
    )
}

/// Answers an `OPTIONS` preflight for a known route.
fn write_no_content(stream: &mut TcpStream) -> Result<(), String> {
    write_head(stream, 204, "No Content", "")
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<(), String> {
    write_head(
        stream,
        200,
        "OK",
        "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n",
    )?;
    stream.flush().map_err(|e| e.to_string())
}

/// SSE writer that reuses one buffer instead of building a `String` per token.
struct SseStream {
    buf: Vec<u8>,
    /// Set as soon as a write fails: the peer is gone, so stop generating.
    cancel: Arc<AtomicBool>,
}

impl SseStream {
    fn new(cancel: Arc<AtomicBool>) -> Self {
        Self {
            buf: Vec::with_capacity(512),
            cancel,
        }
    }

    /// Record that the client vanished and report the write as failed.
    fn gone(&self) -> bool {
        self.cancel.store(true, Ordering::Relaxed);
        false
    }

    /// Write one `data: <json>\n\n` event. Returns `false` on a dead socket.
    fn event(&mut self, stream: &mut TcpStream, val: &Value) -> bool {
        self.buf.clear();
        self.buf.extend_from_slice(b"data: ");
        if serde_json::to_writer(&mut self.buf, val).is_err() {
            return self.gone();
        }
        self.buf.extend_from_slice(b"\n\n");
        if stream
            .write_all(&self.buf)
            .and_then(|()| stream.flush())
            .is_ok()
        {
            return true;
        }
        self.gone()
    }

    /// Write the terminal `data: [DONE]` sentinel.
    fn done(&mut self, stream: &mut TcpStream) -> bool {
        self.buf.clear();
        self.buf.extend_from_slice(b"data: [DONE]\n\n");
        if stream
            .write_all(&self.buf)
            .and_then(|()| stream.flush())
            .is_ok()
        {
            return true;
        }
        self.gone()
    }
}

/// Methods a known route accepts, or `None` when the path is unknown.
/// `OPTIONS` is accepted everywhere a route exists so CORS preflights succeed.
fn allowed_methods(path: &str) -> Option<&'static str> {
    match path {
        "/health" | "/v1/models" => Some("GET"),
        "/v1/chat/completions" | "/v1/completions" | "/tokenize" | "/v1/tokenize" => Some("POST"),
        p if model_id_from_path(p).is_some() => Some("GET"),
        _ => None,
    }
}

/// `{id}` from `/v1/models/{id}`, rejecting empty ids and deeper paths.
fn model_id_from_path(path: &str) -> Option<&str> {
    let id = path.strip_prefix("/v1/models/")?;
    (!id.is_empty() && !id.contains('/')).then_some(id)
}

/// A single `model` object, shaped for both `/v1/models` and `/v1/models/{id}`.
fn model_object(state: &ServerInfo) -> Value {
    json!({
        "id": state.model_id,
        "object": "model",
        "created": state.created,
        "owned_by": "inkwell",
    })
}

fn handle_conn(mut stream: TcpStream, state: &ServerInfo) -> Result<(), String> {
    let req = match read_request(&mut stream) {
        Ok(req) => req,
        Err(e) => return write_error(&mut stream, 400, "invalid_request", &e),
    };
    handle_request(&req, &mut stream, state)
}

/// Route one parsed request. Separated from [`handle_conn`] so the method/path
/// matrix is testable without a socket read.
fn handle_request(
    req: &HttpRequest,
    stream: &mut TcpStream,
    state: &ServerInfo,
) -> Result<(), String> {
    if req.method == "OPTIONS" {
        // Only real routes answer a preflight; an unknown path stays a 404 so a
        // client cannot mistake a typo'd endpoint for a working one.
        return match allowed_methods(&req.path) {
            Some(_) => write_no_content(stream),
            None => write_error(
                stream,
                404,
                "unknown_endpoint",
                &format!("unknown endpoint: OPTIONS {}", req.path),
            ),
        };
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => write_json(
            stream,
            200,
            "OK",
            &json!({
                "status": "ok",
                "model": state.model_id,
                "max_ctx": state.max_ctx,
                "active_conns": state.active_conns.load(Ordering::Relaxed),
            }),
        ),
        ("GET", "/v1/models") => write_json(
            stream,
            200,
            "OK",
            &json!({
                "object": "list",
                "data": [model_object(state)],
            }),
        ),
        ("GET", path) if model_id_from_path(path).is_some() => {
            let id = model_id_from_path(path).unwrap_or_default();
            if id == state.model_id {
                write_json(stream, 200, "OK", &model_object(state))
            } else {
                write_error(
                    stream,
                    404,
                    "model_not_found",
                    &format!("model '{id}' not found; this server serves '{}'", state.model_id),
                )
            }
        }
        ("POST", "/v1/chat/completions") => handle_chat(stream, &req.body, state),
        ("POST", "/v1/completions") => handle_completions(stream, &req.body, state),
        ("POST", "/tokenize" | "/v1/tokenize") => handle_tokenize(stream, &req.body, state),
        _ => match allowed_methods(&req.path) {
            Some(allow) => write_error_with_headers(
                stream,
                405,
                "method_not_allowed",
                &format!(
                    "method {} is not allowed for {}; use {}",
                    req.method, req.path, allow
                ),
                &format!("Allow: {allow}, OPTIONS\r\n"),
            ),
            None => write_error(
                stream,
                404,
                "unknown_endpoint",
                &format!("unknown endpoint: {} {}", req.method, req.path),
            ),
        },
    }
}

#[derive(Deserialize)]
struct ApiToolCallFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Deserialize)]
struct ApiToolCall {
    #[serde(default)]
    id: String,
    function: ApiToolCallFunction,
}

#[derive(Deserialize)]
struct ApiMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ApiToolCall>>,
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Which framing the prompt uses; also selects the matching engine output parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptKind {
    /// Chat template prompt: parse Inkling-2 thinking/text framing.
    Chat,
    /// Raw completion prompt: everything is visible text.
    Raw,
}

/// Sampling knobs shared by both completion endpoints. One definition keeps the
/// two request types from drifting apart.
#[derive(Debug, Deserialize)]
struct SamplingParams {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    n: Option<usize>,
}

impl SamplingParams {
    /// Reject request options this server would otherwise silently ignore: a
    /// silent ignore looks like a working feature that produces wrong output.
    fn validate(&self) -> Result<(), String> {
        if let Some(n) = self.n {
            if n != 1 {
                return Err(format!(
                    "n={n} is not supported: this server returns exactly one choice per request"
                ));
            }
        }
        Ok(())
    }

    /// Build engine parameters from an already validated request.
    fn to_gen(&self, kind: PromptKind, max_tokens: usize) -> Result<GenParams, String> {
        Ok(GenParams {
            max_tokens,
            temperature: self.temperature.unwrap_or(0.0),
            top_p: self.top_p.unwrap_or(0.95),
            top_k: self.top_k.unwrap_or(40),
            min_p: self.min_p.unwrap_or(0.05),
            repeat_penalty: self.repeat_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            seed: self.seed,
            stop: parse_stop(self.stop.as_ref())?,
            chat_mode: kind == PromptKind::Chat,
        })
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(flatten)]
    sampling: SamplingParams,
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    stream: bool,
    #[serde(flatten)]
    sampling: SamplingParams,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct UsageObj {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

fn parse_effort_value(raw: Option<&Value>, default_effort: &str) -> Result<f32, String> {
    match raw {
        None | Some(Value::Null) => parse_effort(Some(default_effort)),
        Some(Value::String(s)) => parse_effort(Some(s)),
        Some(Value::Number(n)) => {
            let s = n.to_string();
            parse_effort(Some(&s))
        }
        Some(other) => Err(format!(
            "reasoning_effort must be a string or number, got {}",
            json_type_name(other)
        )),
    }
}

/// `max_tokens` used when a raw completion request omits `max_tokens`.
const DEFAULT_MAX_TOKENS: usize = 2048;

/// Flatten a chat message `content` value into plain text.
///
/// Strings and `{"type":"text","text":...}` parts are accepted; every other
/// modality is rejected instead of being silently replaced by an empty string.
fn extract_content_text(v: &Value) -> Result<String, String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    out.push_str(s);
                    continue;
                }
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
                if kind != "text" {
                    return Err(format!(
                        "non-text content parts (e.g. {kind}) are not supported"
                    ));
                }
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            Ok(out)
        }
        _ => Ok(String::new()),
    }
}

/// Roles the Inkling chat template understands. Validated up front so a bad
/// request never reaches the engine; the token table itself lives in
/// [`ChatMessage::role_token`] so server and renderer cannot disagree.
fn validate_chat_roles(messages: &[ApiMessage]) -> Result<(), String> {
    for (i, m) in messages.iter().enumerate() {
        if ChatMessage::role_token(&m.role).is_none() {
            return Err(format!("messages[{i}]: unsupported message role: {}", m.role));
        }
    }
    Ok(())
}

/// Reject an unknown `model` field instead of silently serving another model.
fn validate_model(requested: Option<&str>, available: &str) -> Result<(), String> {
    match requested {
        Some(m) if m != available => {
            Err(format!("model '{m}' not found; this server serves '{available}'"))
        }
        _ => Ok(()),
    }
}

/// One `chat.completion.chunk` SSE payload.
fn chat_chunk(id: &str, created: u64, model: &str, delta: &Value, finish_reason: &Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    })
}

fn usage_obj(stats: &GenStats) -> UsageObj {
    UsageObj {
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.completion_tokens,
        total_tokens: stats.prompt_tokens + stats.completion_tokens,
    }
}

/// Drain a non-streaming reply into its text parts and stats.
///
/// A closed channel without a `Done` event means the engine stopped early
/// (shutdown or abort); that is reported as 503 rather than an empty body.
#[derive(Debug)]
struct CollectedReply {
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    stats: GenStats,
}

fn collect_reply(
    rx: mpsc::Receiver<JobEvent>,
) -> Result<CollectedReply, (u16, &'static str, String)> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for ev in rx {
        match ev {
            JobEvent::Chunk(GenChunk::Content(s)) => content.push_str(&s),
            JobEvent::Chunk(GenChunk::Reasoning(s)) => reasoning.push_str(&s),
            JobEvent::Chunk(GenChunk::ToolCall(tc)) => tool_calls.push(tc),
            JobEvent::Tokens(_) => {}
            JobEvent::Done(stats) => {
                return Ok(CollectedReply {
                    content,
                    reasoning,
                    tool_calls,
                    stats,
                });
            }
            JobEvent::Err {
                status,
                code,
                message,
            } => return Err((status, code, message)),
        }
    }
    Err((
        503,
        "service_unavailable",
        "engine stopped before completion".to_owned(),
    ))
}

/// Parse `OpenAI` `tools` definitions for `/v1/chat/completions`.
fn parse_chat_tools(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<Vec<ToolSpec>, String> {
    if let Some(choice) = tool_choice {
        match choice {
            Value::Null => {}
            Value::String(s) if s == "none" => return Ok(Vec::new()),
            Value::String(s) if s == "auto" || s == "required" => {}
            other => {
                return Err(format!(
                    "unsupported tool_choice: {other}; supported values are \"auto\", \"none\", or \"required\""
                ));
            }
        }
    }
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
    let defs = match tools {
        Value::Null => return Ok(Vec::new()),
        Value::Array(arr) => arr,
        other => {
            return Err(format!(
                "tools must be an array, got {}",
                json_type_name(other)
            ));
        }
    };
    let mut out = Vec::with_capacity(defs.len());
    for (i, item) in defs.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(format!("tools[{i}] must be an object"));
        };
        let tool_type = obj
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function")
            .to_owned();
        if tool_type != "function" {
            return Err(format!(
                "tools[{i}]: unsupported tool type '{tool_type}' (only 'function' is supported)"
            ));
        }
        let fn_obj = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("tools[{i}].function.name must be a non-empty string"))?
            .to_owned();
        let description = fn_obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = fn_obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({}));
        out.push(ToolSpec {
            tool_type,
            name,
            description,
            parameters,
        });
    }
    Ok(out)
}

fn parse_api_tool_calls(raw: Option<&[ApiToolCall]>) -> Result<Vec<ToolCall>, String> {
    let Some(calls) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(calls.len());
    for (i, tc) in calls.iter().enumerate() {
        let name = tc.function.name.trim();
        if name.is_empty() {
            return Err(format!(
                "tool_calls[{i}].function.name must be a non-empty string"
            ));
        }
        let arguments = match &tc.function.arguments {
            Value::Null => "{}".to_owned(),
            Value::String(s) => {
                if s.trim().is_empty() {
                    "{}".to_owned()
                } else {
                    let parsed: Value = serde_json::from_str(s).map_err(|e| {
                        format!("tool_calls[{i}].function.arguments is not valid JSON: {e}")
                    })?;
                    if !parsed.is_object() {
                        return Err(format!(
                            "tool_calls[{i}].function.arguments must decode to a JSON object"
                        ));
                    }
                    s.clone()
                }
            }
            Value::Object(_) => serde_json::to_string(&tc.function.arguments)
                .map_err(|e| format!("tool_calls[{i}].function.arguments serialization failed: {e}"))?,
            other => {
                return Err(format!(
                    "tool_calls[{i}].function.arguments must be a JSON string or object, got {}",
                    json_type_name(other)
                ));
            }
        };
        out.push(ToolCall {
            id: tc.id.clone(),
            name: name.to_owned(),
            arguments,
        });
    }
    Ok(out)
}

fn format_tool_call_json(id: &str, idx: usize, tc: &ToolCall) -> Value {
    let call_id = if tc.id.is_empty() {
        format!("call_{id}_{idx}")
    } else {
        tc.id.clone()
    };
    json!({
        "id": call_id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": tc.arguments,
        },
    })
}

/// The API caps `stop` at four sequences.
const MAX_STOP_SEQUENCES: usize = 4;

/// JSON type name for a validation message.
fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Validate and collect `stop` (a string or an array of up to four strings).
///
/// A non-string entry used to be dropped silently, which made the answer run
/// past a stop sequence the client thought it had set.
fn parse_stop(v: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(v) = v else { return Ok(Vec::new()) };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(arr) => {
            if arr.len() > MAX_STOP_SEQUENCES {
                return Err(format!(
                    "stop accepts at most {MAX_STOP_SEQUENCES} sequences, got {}",
                    arr.len()
                ));
            }
            arr.iter()
                .enumerate()
                .map(|(i, entry)| match entry {
                    Value::String(s) => Ok(s.clone()),
                    other => Err(format!(
                        "stop[{i}] must be a string, got {}",
                        json_type_name(other)
                    )),
                })
                .collect()
        }
        other => Err(format!(
            "stop must be a string or an array of strings, got {}",
            json_type_name(other)
        )),
    }
}

/// One request summary line, shared by both completion routes.
fn log_stats(route: &str, stats: &GenStats) {
    eprintln!(
        "{route} prompt={} ({:.1} tok/s) gen={} ({:.1} tok/s) finish={}",
        stats.prefilled_tokens,
        stats.prefill_tps(),
        stats.completion_tokens,
        stats.decode_tps(),
        stats.finish_reason
    );
}

fn handle_chat(stream: &mut TcpStream, body: &[u8], state: &ServerInfo) -> Result<(), String> {
    let req: ChatRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return write_error(stream, 400, "invalid_request", &format!("invalid JSON: {e}"))
        }
    };
    if req.messages.is_empty() {
        return write_error(stream, 400, "invalid_request", "messages must not be empty");
    }
    if let Err(e) = validate_model(req.model.as_deref(), &state.model_id) {
        return write_error(stream, 404, "model_not_found", &e);
    }

    let effort = match parse_effort_value(req.reasoning_effort.as_ref(), &state.default_effort) {
        Ok(v) => v,
        Err(e) => return write_error(stream, 400, "invalid_request", &e),
    };

    // Validate roles directly: rendering a throwaway prompt here only to
    // discard it doubled the template + tokenizer work per request.
    if let Err(e) = validate_chat_roles(&req.messages) {
        return write_error(stream, 400, "invalid_request", &e);
    }
    if let Err(e) = req.sampling.validate() {
        return write_error(stream, 400, "invalid_request", &e);
    }
    let tools = match parse_chat_tools(req.tools.as_ref(), req.tool_choice.as_ref()) {
        Ok(t) => t,
        Err(e) => return write_error(stream, 400, "invalid_request", &e),
    };
    let mut msgs = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        let content = match extract_content_text(&m.content) {
            Ok(c) => c,
            Err(e) => return write_error(stream, 400, "invalid_request", &e),
        };
        let tool_calls = match parse_api_tool_calls(m.tool_calls.as_deref()) {
            Ok(tc) => tc,
            Err(e) => return write_error(stream, 400, "invalid_request", &e),
        };
        msgs.push(ChatMessage {
            role: m.role.clone(),
            content,
            reasoning_content: m.reasoning_content.clone(),
            name: m.name.clone(),
            tool_call_id: m.tool_call_id.clone(),
            tool_calls,
        });
    }

    let max_tokens = req
        .max_completion_tokens
        .or(req.sampling.max_tokens)
        .unwrap_or(state.max_ctx);
    let params = match req.sampling.to_gen(PromptKind::Chat, max_tokens) {
        Ok(p) => p,
        Err(e) => return write_error(stream, 400, "invalid_request", &e),
    };

    let model_name = state.model_id.clone();
    let id = next_id("chatcmpl");
    let created = unix_secs();
    let wants_stream = req.stream;
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);

    let cancel = Arc::new(AtomicBool::new(false));
    let (ev_tx, ev_rx) = mpsc::channel();
    if state
        .jobs
        .try_send(InferJob {
            prompt: PromptInput::Chat {
                messages: msgs,
                tools,
                effort,
            },
            params,
            cancel: Arc::clone(&cancel),
            reply: ev_tx,
        })
        .is_err()
    {
        return write_error(
            stream,
            503,
            "service_unavailable",
            "inference queue is full",
        );
    }

    if wants_stream {
        if write_sse_headers(stream).is_err() {
            cancel.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let mut sse = SseStream::new(cancel);
        let init_chunk = chat_chunk(
            &id,
            created,
            &model_name,
            &json!({"role": "assistant", "content": ""}),
            &Value::Null,
        );
        if !sse.event(stream, &init_chunk) {
            return Ok(());
        }

        let mut streamed_tool_calls = 0usize;
        for ev in ev_rx {
            match ev {
                JobEvent::Chunk(chunk) => {
                    let delta = match chunk {
                        GenChunk::Content(s) => json!({"content": s}),
                        GenChunk::Reasoning(s) => json!({"reasoning_content": s}),
                        GenChunk::ToolCall(tc) => {
                            let idx = streamed_tool_calls;
                            streamed_tool_calls += 1;
                            let mut entry = format_tool_call_json(&id, idx, &tc);
                            entry["index"] = json!(idx);
                            json!({"tool_calls": [entry]})
                        }
                    };
                    let msg = chat_chunk(&id, created, &model_name, &delta, &Value::Null);
                    if !sse.event(stream, &msg) {
                        return Ok(());
                    }
                }
                JobEvent::Tokens(_) => {}
                JobEvent::Done(stats) => {
                    let finish_str = if streamed_tool_calls > 0 && stats.finish_reason == "stop" {
                        "tool_calls"
                    } else {
                        stats.finish_reason
                    };
                    let finish_reason = json!(finish_str);
                    let final_ev =
                        chat_chunk(&id, created, &model_name, &json!({}), &finish_reason);
                    if !sse.event(stream, &final_ev) {
                        return Ok(());
                    }
                    if include_usage {
                        // OpenAI reports usage in its own trailing chunk with
                        // no choices, after the finish_reason chunk.
                        let usage_chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": usage_obj(&stats),
                        });
                        if !sse.event(stream, &usage_chunk) {
                            return Ok(());
                        }
                    }
                    let _ = sse.done(stream);
                    log_stats("POST /v1/chat/completions stream=true", &stats);
                    return Ok(());
                }
                JobEvent::Err {
                    status,
                    code,
                    message,
                } => {
                    let _ = sse.event(stream, &error_payload(status, code, &message));
                    return Ok(());
                }
            }
        }
        return Ok(());
    }

    let reply = match collect_reply(ev_rx) {
        Ok(reply) => reply,
        Err((status, code, message)) => return write_error(stream, status, code, &message),
    };

    let has_tool_calls = !reply.tool_calls.is_empty();
    let content_val = if has_tool_calls && reply.content.is_empty() {
        Value::Null
    } else {
        Value::String(reply.content)
    };
    let mut message = json!({
        "role": "assistant",
        "content": content_val,
    });
    if !reply.reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reply.reasoning);
    }
    if has_tool_calls {
        let calls: Vec<Value> = reply
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, tc)| format_tool_call_json(&id, i, tc))
            .collect();
        message["tool_calls"] = Value::Array(calls);
    }
    let finish_reason = if has_tool_calls && reply.stats.finish_reason == "stop" {
        "tool_calls"
    } else {
        reply.stats.finish_reason
    };

    log_stats("POST /v1/chat/completions stream=false", &reply.stats);

    write_json(
        stream,
        200,
        "OK",
        &json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }],
            "usage": usage_obj(&reply.stats),
        }),
    )
}

#[derive(Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

fn handle_tokenize(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerInfo,
) -> Result<(), String> {
    let req: TokenizeRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return write_error(stream, 400, "invalid_request", &format!("invalid JSON: {e}"))
        }
    };
    let Some(text) = req.prompt.or(req.content).or(req.text) else {
        return write_error(
            stream,
            400,
            "invalid_request",
            "tokenize requires one of 'prompt', 'content', or 'text'",
        );
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (ev_tx, ev_rx) = mpsc::channel();
    if state
        .jobs
        .try_send(InferJob {
            prompt: PromptInput::Tokenize(text),
            params: GenParams::default(),
            cancel,
            reply: ev_tx,
        })
        .is_err()
    {
        return write_error(
            stream,
            503,
            "service_unavailable",
            "inference queue is full",
        );
    }
    match ev_rx.recv() {
        Ok(JobEvent::Tokens(tokens)) => {
            let count = tokens.len();
            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "tokens": tokens,
                    "count": count,
                    "length": count,
                }),
            )
        }
        Ok(JobEvent::Err {
            status,
            code,
            message,
        }) => write_error(stream, status, code, &message),
        _ => write_error(
            stream,
            503,
            "service_unavailable",
            "engine stopped before tokenize completed",
        ),
    }
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    state: &ServerInfo,
) -> Result<(), String> {
    let req: CompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            return write_error(stream, 400, "invalid_request", &format!("invalid JSON: {e}"))
        }
    };
    let prompt_text = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr.first().and_then(Value::as_str).unwrap_or("").to_owned(),
        _ => return write_error(stream, 400, "invalid_request", "prompt must be a string"),
    };
    if prompt_text.is_empty() {
        return write_error(stream, 400, "invalid_request", "prompt must not be empty");
    }
    if let Err(e) = validate_model(req.model.as_deref(), &state.model_id) {
        return write_error(stream, 404, "model_not_found", &e);
    }
    if let Err(e) = req.sampling.validate() {
        return write_error(stream, 400, "invalid_request", &e);
    }

    let params = match req
        .sampling
        .to_gen(PromptKind::Raw, req.sampling.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS))
    {
        Ok(p) => p,
        Err(e) => return write_error(stream, 400, "invalid_request", &e),
    };

    let model_name = state.model_id.clone();
    let id = next_id("cmpl");
    let created = unix_secs();
    let wants_stream = req.stream;

    let cancel = Arc::new(AtomicBool::new(false));
    let (ev_tx, ev_rx) = mpsc::channel();
    if state
        .jobs
        .try_send(InferJob {
            prompt: PromptInput::Raw(prompt_text),
            params,
            cancel: Arc::clone(&cancel),
            reply: ev_tx,
        })
        .is_err()
    {
        return write_error(
            stream,
            503,
            "service_unavailable",
            "inference queue is full",
        );
    }

    if wants_stream {
        if write_sse_headers(stream).is_err() {
            cancel.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let mut sse = SseStream::new(cancel);
        for ev in ev_rx {
            match ev {
                JobEvent::Chunk(GenChunk::Content(s)) => {
                    let payload = json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "text": s,
                            "finish_reason": Value::Null,
                        }],
                    });
                    if !sse.event(stream, &payload) {
                        return Ok(());
                    }
                }
                JobEvent::Chunk(GenChunk::Reasoning(_) | GenChunk::ToolCall(_))
                | JobEvent::Tokens(_) => {}
                JobEvent::Done(stats) => {
                    let payload = json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "text": "",
                            "finish_reason": stats.finish_reason,
                        }],
                    });
                    let _ = sse.event(stream, &payload);
                    let _ = sse.done(stream);
                    log_stats("POST /v1/completions stream=true", &stats);
                    return Ok(());
                }
                JobEvent::Err {
                    status,
                    code,
                    message,
                } => {
                    let _ = sse.event(stream, &error_payload(status, code, &message));
                    return Ok(());
                }
            }
        }
        return Ok(());
    }

    let CollectedReply {
        content: text,
        stats,
        ..
    } = match collect_reply(ev_rx) {
        Ok(reply) => reply,
        Err((status, code, message)) => return write_error(stream, status, code, &message),
    };
    log_stats("POST /v1/completions stream=false", &stats);

    write_json(
        stream,
        200,
        "OK",
        &json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": stats.finish_reason,
            }],
            "usage": usage_obj(&stats),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Shutdown;

    fn parse_request_bytes(bytes: &[u8]) -> Result<HttpRequest, String> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let mut client = TcpStream::connect(addr).map_err(|e| e.to_string())?;
        let (mut server_side, _) = listener.accept().map_err(|e| e.to_string())?;
        client.write_all(bytes).map_err(|e| e.to_string())?;
        client
            .shutdown(Shutdown::Write)
            .map_err(|e| e.to_string())?;
        read_request(&mut server_side)
    }

    #[test]
    fn parses_bounded_valid_request() {
        let req = parse_request_bytes(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        )
        .expect("valid request");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.body, b"{}");
    }

    #[test]
    fn rejects_overlong_request_line_without_allocating_it() {
        let mut bytes = b"GET /".to_vec();
        bytes.extend(std::iter::repeat_n(b'a', 9000));
        bytes.extend_from_slice(b" HTTP/1.1\r\n\r\n");
        assert!(parse_request_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_unterminated_header_block() {
        let mut bytes = b"POST / HTTP/1.1\r\n".to_vec();
        for i in 0..128 {
            bytes.extend_from_slice(format!("x-{i}: y\r\n").as_bytes());
        }
        assert!(parse_request_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_conflicting_or_combined_framing() {
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx"
        )
        .is_err());
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        )
        .is_err());
    }

    #[test]
    fn parses_valid_multi_chunk_body_and_ignores_trailers() {
        let req = parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5\r\npedia\r\n0\r\nX-Checksum: ignored\r\n\r\n",
        )
        .expect("valid chunked request");
        assert_eq!(req.body, b"Wikipedia");
    }

    #[test]
    fn parses_chunk_extensions() {
        let req = parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n4;foo=bar;baz\r\nWiki\r\n0\r\n\r\n",
        )
        .expect("chunk extensions");
        assert_eq!(req.body, b"Wiki");
    }

    #[test]
    fn rejects_chunked_body_over_cap_before_reading_it() {
        let bytes = format!(
            "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
            16 * 1024 * 1024 + 1
        );
        assert!(parse_request_bytes(bytes.as_bytes()).is_err());
    }

    #[test]
    fn rejects_malformed_chunk_size() {
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nWiki\r\n0\r\n\r\n"
        )
        .is_err());
    }

    #[test]
    fn rejects_truncated_chunked_body() {
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWi"
        )
        .is_err());
        assert!(parse_request_bytes(
            b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki"
        )
        .is_err());
    }

    #[test]
    fn rejects_header_line_without_colon() {
        let err = parse_request_bytes(b"POST / HTTP/1.1\r\nBroken-Header\r\n\r\n")
            .expect_err("malformed header line must be rejected");
        assert!(err.contains("missing ':'"), "unexpected error: {err}");
    }

    /// A response captured from a handler driven against a real socket pair.
    struct RawResponse {
        status: u16,
        head: String,
        body: String,
    }

    /// Drive one handler against a real socket pair and read its whole response.
    fn capture(write: impl FnOnce(&mut TcpStream) -> Result<(), String>) -> RawResponse {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let mut client = TcpStream::connect(addr).expect("connect test client");
        let (mut server_side, _) = listener.accept().expect("accept test client");
        write(&mut server_side).expect("write response");
        drop(server_side);
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).expect("read response");
        let text = String::from_utf8(raw).expect("utf8 response");
        let (head, body) = text.split_once("\r\n\r\n").expect("response separator");
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .expect("status code");
        RawResponse {
            status,
            head: head.to_owned(),
            body: body.to_owned(),
        }
    }

    /// Same as [`capture`] for responses that carry a JSON body.
    fn capture_response(write: impl FnOnce(&mut TcpStream) -> Result<(), String>) -> (u16, Value) {
        let raw = capture(write);
        (
            raw.status,
            serde_json::from_str(&raw.body).expect("json body"),
        )
    }

    fn request(method: &str, path: &str, body: &[u8]) -> HttpRequest {
        HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            body: body.to_vec(),
        }
    }

    fn route(req: &HttpRequest, state: &ServerInfo) -> RawResponse {
        capture(|s| handle_request(req, s, state))
    }

    fn test_state() -> (ServerInfo, mpsc::Receiver<InferJob>) {
        let (tx, rx) = mpsc::sync_channel(4);
        let state = ServerInfo {
            model_id: "inkling-test".to_owned(),
            max_ctx: 4096,
            default_effort: "none".to_owned(),
            created: 1,
            jobs: tx,
            active_conns: AtomicU64::new(0),
        };
        (state, rx)
    }

    fn api_msg(role: &str) -> ApiMessage {
        ApiMessage {
            role: role.to_owned(),
            content: Value::Null,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    #[test]
    fn openai_error_json_uses_string_code_and_status_matched_type() {
        let cases = [
            (400u16, "invalid_request", "invalid_request_error"),
            (404, "model_not_found", "not_found_error"),
            (500, "internal_error", "server_error"),
            (503, "service_unavailable", "server_error"),
        ];
        for (status, code, error_type) in cases {
            let (got_status, body) =
                capture_response(|s| write_error(s, status, code, "boom"));
            assert_eq!(got_status, status);
            assert!(
                body["error"]["code"].is_string(),
                "error.code must be a JSON string: {body}"
            );
            assert_eq!(body["error"]["code"], json!(code));
            assert_eq!(body["error"]["type"], json!(error_type));
            assert_eq!(body["error"]["message"], json!("boom"));
        }
    }

    #[test]
    fn validate_chat_roles_accepts_known_roles_only() {
        let ok = [
            api_msg("system"),
            api_msg("developer"),
            api_msg("user"),
            api_msg("assistant"),
            api_msg("tool"),
        ];
        assert!(validate_chat_roles(&ok).is_ok());
        let err = validate_chat_roles(&[api_msg("user"), api_msg("robot")])
            .expect_err("unknown role must be rejected");
        assert_eq!(err, "messages[1]: unsupported message role: robot");
    }

    #[test]
    fn validate_model_rejects_a_different_model_id() {
        assert!(validate_model(None, "inkling-test").is_ok());
        assert!(validate_model(Some("inkling-test"), "inkling-test").is_ok());
        assert!(validate_model(Some("other"), "inkling-test").is_err());
    }

    #[test]
    fn handle_chat_returns_404_for_an_unknown_model() {
        let (state, _jobs) = test_state();
        let body = br#"{"model":"not-here","messages":[{"role":"user","content":"hi"}]}"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 404);
        assert_eq!(json["error"]["code"], json!("model_not_found"));
        assert_eq!(json["error"]["type"], json!("not_found_error"));
    }

    #[test]
    fn handle_chat_rejects_non_text_content_parts() {
        let (state, _jobs) = test_state();
        let body = br#"{"messages":[{"role":"user","content":[{"type":"text","text":"what is this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}]}"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["code"], json!("invalid_request"));
    }

    #[test]
    fn extract_content_text_accepts_text_and_rejects_other_modalities() {
        assert_eq!(
            extract_content_text(&json!("plain")).expect("string content"),
            "plain"
        );
        assert_eq!(
            extract_content_text(&json!([{"type": "text", "text": "a"}, {"text": "b"}]))
                .expect("text parts"),
            "ab"
        );
        let err = extract_content_text(&json!([{"type": "image_url", "image_url": {"url": "x"}}]))
            .expect_err("image parts are unsupported");
        assert_eq!(
            err,
            "non-text content parts (e.g. image_url) are not supported"
        );
    }

    #[test]
    fn aborted_non_stream_reply_reports_503_instead_of_an_empty_body() {
        let (tx, rx) = mpsc::channel::<JobEvent>();
        drop(tx);
        let (status, code, _message) = collect_reply(rx).expect_err("aborted reply");
        assert_eq!(status, 503);
        assert_eq!(code, "service_unavailable");
    }

    #[test]
    fn engine_errors_carry_the_right_status_and_code() {
        let overflow = "prompt length (2048) exceeds max_ctx (1024)";
        assert_eq!(engine_error_status(overflow), 400);
        assert_eq!(engine_error_code(400, overflow), "context_length_exceeded");
        assert_eq!(engine_error_status("decode error: bad utf8"), 500);
        assert_eq!(
            engine_error_code(500, "decode error: bad utf8"),
            "internal_error"
        );
    }

    #[test]
    fn parse_stop_accepts_a_string_an_array_or_nothing() {
        assert_eq!(parse_stop(None).expect("no stop"), Vec::<String>::new());
        assert_eq!(
            parse_stop(Some(&json!(null))).expect("null stop"),
            Vec::<String>::new()
        );
        assert_eq!(
            parse_stop(Some(&json!("END"))).expect("string stop"),
            vec!["END".to_owned()]
        );
        assert_eq!(
            parse_stop(Some(&json!(["a", "b"]))).expect("array stop"),
            vec!["a".to_owned(), "b".to_owned()]
        );
    }

    #[test]
    fn parse_stop_rejects_non_strings_and_more_than_four_sequences() {
        let err = parse_stop(Some(&json!(["ok", 7]))).expect_err("non-string entry");
        assert_eq!(err, "stop[1] must be a string, got a number");

        let err = parse_stop(Some(&json!(5))).expect_err("non-string stop");
        assert_eq!(
            err,
            "stop must be a string or an array of strings, got a number"
        );

        let err = parse_stop(Some(&json!(["1", "2", "3", "4", "5"]))).expect_err("too many");
        assert_eq!(err, "stop accepts at most 4 sequences, got 5");
        assert!(parse_stop(Some(&json!(["1", "2", "3", "4"]))).is_ok());
    }

    #[test]
    fn sampling_params_plumb_presence_and_frequency_penalties() {
        let req: ChatRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"presence_penalty":0.5,"frequency_penalty":0.25,"stop":["END"]}"#,
        )
        .expect("valid chat request");
        let params = req.sampling.to_gen(PromptKind::Chat, 16).expect("gen params");
        assert!((params.presence_penalty - 0.5).abs() < f32::EPSILON);
        assert!((params.frequency_penalty - 0.25).abs() < f32::EPSILON);
        assert_eq!(params.stop, vec!["END".to_owned()]);
        assert!(params.chat_mode);
        assert_eq!(params.max_tokens, 16);

        // Omitted penalties stay disabled, so greedy decoding is unchanged.
        let raw: CompletionRequest =
            serde_json::from_str(r#"{"prompt":"hi"}"#).expect("valid completion request");
        let params = raw.sampling.to_gen(PromptKind::Raw, 8).expect("gen params");
        assert_eq!(params.presence_penalty, 0.0);
        assert_eq!(params.frequency_penalty, 0.0);
        assert!(!params.chat_mode);
        assert_eq!(params.max_tokens, 8);
    }

    #[test]
    fn handle_chat_rejects_multiple_choices_instead_of_ignoring_n() {
        let (state, _jobs) = test_state();
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"n":2}"#;
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["code"], json!("invalid_request"));
        let message = json["error"]["message"].as_str().expect("message text");
        assert!(message.contains("n=2"), "unexpected message: {message}");
    }

    #[test]
    fn handle_chat_validates_and_serves_tool_calls() {
        // Malformed tool definition (missing function.name) is rejected with 400.
        let (state, _jobs) = test_state();
        let bad = br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function"}]}"#;
        let (status, json) = capture_response(|s| handle_chat(s, bad, &state));
        assert_eq!(status, 400);
        assert_eq!(json["error"]["code"], json!("invalid_request"));
        let message = json["error"]["message"].as_str().expect("message text");
        assert!(message.contains("tools[0]"), "unexpected message: {message}");

        // Valid tools request returns tool_calls and finish_reason="tool_calls".
        let (state, jobs) = test_state();
        let body = br#"{
            "messages":[{"role":"user","content":"Weather in Paris?"}],
            "tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
        }"#;
        let worker = std::thread::spawn(move || {
            let job = jobs.recv().expect("queued job");
            match &job.prompt {
                PromptInput::Chat { tools, .. } => {
                    assert_eq!(tools.len(), 1);
                    assert_eq!(tools[0].name, "get_weather");
                }
                PromptInput::Raw(_) | PromptInput::Tokenize(_) => panic!("expected chat prompt"),
            }
            let _ = job.reply.send(JobEvent::Chunk(GenChunk::Reasoning("Need weather.".to_owned())));
            let _ = job.reply.send(JobEvent::Chunk(GenChunk::ToolCall(ToolCall {
                id: String::new(),
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Paris"}"#.to_owned(),
            })));
            let _ = job.reply.send(JobEvent::Done(GenStats {
                prompt_tokens: 42,
                prefilled_tokens: 42,
                completion_tokens: 12,
                prefill_ms: 10.0,
                decode_ms: 100.0,
                finish_reason: "stop",
            }));
        });
        let (status, json) = capture_response(|s| handle_chat(s, body, &state));
        worker.join().expect("worker thread");
        assert_eq!(status, 200);
        assert_eq!(json["choices"][0]["finish_reason"], json!("tool_calls"));
        assert_eq!(json["choices"][0]["message"]["content"], Value::Null);
        assert_eq!(
            json["choices"][0]["message"]["reasoning_content"],
            json!("Need weather.")
        );
        let calls = json["choices"][0]["message"]["tool_calls"]
            .as_array()
            .expect("tool_calls array");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["type"], json!("function"));
        assert_eq!(calls[0]["function"]["name"], json!("get_weather"));
        assert_eq!(calls[0]["function"]["arguments"], json!(r#"{"city":"Paris"}"#));
    }

    #[test]
    fn handle_chat_streams_tool_calls_over_sse() {
        let (state, jobs) = test_state();
        let body = br#"{
            "stream": true,
            "messages":[
                {"role":"user","content":"Weather in Paris?"},
                {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
                {"role":"tool","tool_call_id":"call_0","content":"{\"temp_c\":17}"}
            ],
            "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]
        }"#;
        let worker = std::thread::spawn(move || {
            let job = jobs.recv().expect("queued job");
            match &job.prompt {
                PromptInput::Chat { messages, tools, .. } => {
                    assert_eq!(tools.len(), 1);
                    assert_eq!(messages.len(), 3);
                    assert_eq!(messages[1].tool_calls.len(), 1);
                    assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_0"));
                }
                PromptInput::Raw(_) | PromptInput::Tokenize(_) => panic!("expected chat prompt"),
            }
            let _ = job.reply.send(JobEvent::Chunk(GenChunk::ToolCall(ToolCall {
                id: String::new(),
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Lyon"}"#.to_owned(),
            })));
            let _ = job.reply.send(JobEvent::Done(GenStats {
                prompt_tokens: 50,
                prefilled_tokens: 10,
                completion_tokens: 8,
                prefill_ms: 5.0,
                decode_ms: 80.0,
                finish_reason: "stop",
            }));
        });
        let raw = capture(|s| handle_chat(s, body, &state));
        worker.join().expect("worker thread");
        assert_eq!(raw.status, 200);
        assert!(raw.body.contains(r#""tool_calls":[{"function":{"arguments":"{\"city\":\"Lyon\"}","name":"get_weather"}"#), "missing tool_calls delta in SSE: {}", raw.body);
        assert!(raw.body.contains(r#""finish_reason":"tool_calls""#), "missing tool_calls finish_reason in SSE: {}", raw.body);
    }

    #[test]
    fn handle_tokenize_accepts_prompt_content_or_text() {
        let (state, jobs) = test_state();
        let worker = std::thread::spawn(move || {
            let job = jobs.recv().expect("queued job");
            match job.prompt {
                PromptInput::Tokenize(ref s) => assert_eq!(s, "hello world"),
                _ => panic!("expected tokenize job"),
            }
            let _ = job.reply.send(JobEvent::Tokens(vec![10, 20, 30]));
        });
        let resp = route(
            &request("POST", "/tokenize", br#"{"prompt":"hello world"}"#),
            &state,
        );
        worker.join().expect("worker");
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json");
        assert_eq!(body["count"], json!(3));
        assert_eq!(body["length"], json!(3));
        assert_eq!(body["tokens"], json!([10, 20, 30]));
    }

    #[test]
    fn wrong_method_on_a_known_path_is_405_with_allow() {
        let (state, _jobs) = test_state();

        let resp = route(&request("GET", "/v1/chat/completions", b""), &state);
        assert_eq!(resp.status, 405);
        assert!(
            resp.head.contains("Allow: POST, OPTIONS"),
            "405 must advertise the allowed methods: {}",
            resp.head
        );
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("method_not_allowed"));
        assert_eq!(body["error"]["type"], json!("invalid_request_error"));

        let resp = route(&request("POST", "/v1/models", b"{}"), &state);
        assert_eq!(resp.status, 405);
        assert!(
            resp.head.contains("Allow: GET, OPTIONS"),
            "405 must advertise the allowed methods: {}",
            resp.head
        );
    }

    #[test]
    fn options_is_204_on_known_routes_and_404_elsewhere() {
        let (state, _jobs) = test_state();

        let resp = route(&request("OPTIONS", "/health", b""), &state);
        assert_eq!(resp.status, 204);
        assert!(resp.head.contains("Access-Control-Allow-Origin: *"));

        let resp = route(&request("OPTIONS", "/v1/models/inkling-test", b""), &state);
        assert_eq!(resp.status, 204);

        let resp = route(&request("OPTIONS", "/v1/unknown", b""), &state);
        assert_eq!(resp.status, 404);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("unknown_endpoint"));
    }

    #[test]
    fn models_by_id_returns_the_model_or_404() {
        let (state, _jobs) = test_state();

        let resp = route(&request("GET", "/v1/models/inkling-test", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["id"], json!("inkling-test"));
        assert_eq!(body["object"], json!("model"));
        assert_eq!(body["owned_by"], json!("inkwell"));

        let resp = route(&request("GET", "/v1/models/nope", b""), &state);
        assert_eq!(resp.status, 404);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["error"]["code"], json!("model_not_found"));
        assert_eq!(body["error"]["type"], json!("not_found_error"));

        // `/v1/models/` is not a model id, and `/v1/models` is the list route.
        let resp = route(&request("GET", "/v1/models/", b""), &state);
        assert_eq!(resp.status, 404);
        let resp = route(&request("GET", "/v1/models", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["object"], json!("list"));
        assert_eq!(body["data"][0]["id"], json!("inkling-test"));
    }

    #[test]
    fn health_reports_active_connections() {
        let (state, _jobs) = test_state();
        state.active_conns.store(3, Ordering::Relaxed);
        let resp = route(&request("GET", "/health", b""), &state);
        assert_eq!(resp.status, 200);
        let body: Value = serde_json::from_str(&resp.body).expect("json body");
        assert_eq!(body["status"], json!("ok"));
        assert_eq!(body["active_conns"], json!(3));
        assert_eq!(body["max_ctx"], json!(4096));
    }

    #[test]
    fn unavailable_responses_tell_the_client_to_retry() {
        let resp = capture(|s| write_error(s, 503, "service_unavailable", "busy"));
        assert_eq!(resp.status, 503);
        assert!(
            resp.head.contains("Retry-After: 1"),
            "503 must carry Retry-After: {}",
            resp.head
        );

        // No other status advertises a retry delay.
        let resp = capture(|s| write_error(s, 400, "invalid_request", "bad"));
        assert!(!resp.head.contains("Retry-After"));
    }
}
