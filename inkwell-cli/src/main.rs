//! `inkwell` CLI: run, chat, serve (OpenAI-compatible), and benchmark Inkling-2 EXL3/GGUF models.

mod chat_template;
mod cli_ui;
mod dev;
mod engine;
mod models;
mod server;
mod update;

const HELP_TEXT: &str = concat!(
    "inkwell ",
    env!("CARGO_PKG_VERSION"),
    " — local EXL3/GGUF inference engine for Inkling-2\n\
\n\
USAGE:\n\
  inkwell serve [model] [OPTIONS]       Start OpenAI-compatible HTTP/SSE server (interactive picker if model omitted)\n\
  inkwell chat  [model] [OPTIONS]       Interactive multi-turn terminal chat (interactive picker if model omitted)\n\
  inkwell run   <model> -p <prompt>     One-shot streaming generation\n\
  inkwell models                        List local EXL3 models and Hugging Face EXL3 presets\n\
  inkwell update [--check|--rollback|--refresh-wrapper|--version <tag>]\n\
                                        Update inkwell from GitHub Releases (SHA-256 verified)\n\
  inkwell <model> --run                 Legacy benchmark harness\n\
\n\
GLOBAL OPTIONS:\n\
  -h, --help              Show this help and exit\n\
  -V, --version           Show the version and exit\n\
  --dev                   Developer diagnostics (same as INKWELL_DEV=1)\n\
\n\
UPDATE OPTIONS:\n\
  --check                 Check for a newer release without installing\n\
  --rollback              Switch back to the previously installed version\n\
  --refresh-wrapper       Rewrite ~/.local/bin/inkwell for the active version\n\
  --version <tag>         Install a specific release tag (e.g. v0.1.2)\n\
\n\
SERVE OPTIONS:\n\
  -v, --verbose           Verbose diagnostics (same as --dev)\n\
  --host <addr>           Bind address (default: 127.0.0.1)\n\
  --port <port>           Bind port (default: 8080; 0 picks an ephemeral port)\n\
  --ctx <tokens>          Max context length, 256..=1048576 (default: 4096)\n\
  --effort <level>        Default reasoning effort: none|minimal|low|medium|high|xhigh|max (default: none)\n\
\n\
CHAT / RUN OPTIONS:\n\
  -v, --verbose           Verbose diagnostics (same as --dev)\n\
  -p, --prompt <text>     Prompt text (required for `run`, rejected by `chat`)\n\
  --system <text>         System prompt\n\
  --ctx <tokens>          Max context length, 256..=1048576 (default: 4096)\n\
  --max-tokens <n>        Max generated tokens, >= 1 (default: 2048)\n\
  --temp <f32>            Sampling temperature, finite and >= 0.0; 0.0 = greedy (default: 0.0)\n\
  --top-p <f32>           Nucleus sampling threshold, (0.0, 1.0] (default: 0.95)\n\
  --top-k <n>             Top-k sampling cap (default: 40; 0 = off)\n\
  --effort <level>        Reasoning effort: none|minimal|low|medium|high|xhigh|max (default: none)\n\
  --raw                   Skip chat template (`run` only, rejected by `chat`)\n\
\n\
ENVIRONMENT:\n\
  INKWELL_MODELS_DIR      Directory scanned for local EXL3 models (default: ~/models)\n\
  INKWELL_DEV             Developer diagnostics: 1/0, true/false (same as --dev)\n\
  INKWELL_VERBOSE         Alias for INKWELL_DEV\n\
\n\
CONFIG:\n\
  $XDG_CONFIG_HOME/inkwell/config.toml\n\
                          Optional profile defaults; only top-level `dev = true`\n\
                          and `verbose = true` are read ([serve] and other\n\
                          sections are ignored)\n\
\n\
EXIT CODES:\n\
  0  Success, including a cancelled model picker\n\
  1  Runtime error (the invocation was valid but the run failed)\n\
  2  Usage error (unknown/missing/bad arguments); nothing was run\n\
"
);

/// `inkwell models --help`.
const MODELS_HELP: &str = "\
Usage: inkwell models\n\
\n\
List the EXL3 models installed under INKWELL_MODELS_DIR (default: ~/models)\n\
together with the curated Hugging Face presets that are not downloaded yet.\n\
A directory is listed only when model.safetensors.index.json is present and\n\
every weight shard the index names is on disk and non-empty.\n\
\n\
Options:\n\
  -h, --help             Show this help and exit\n\
\n\
Environment:\n\
  INKWELL_MODELS_DIR     Model root directory (default: ~/models)\n\
  INKWELL_VISION         Soft vision-tower flag: 1/0, true/false (default: off)\n\
\n\
Interactively (stdin + stdout are terminals) `inkwell serve` / `inkwell chat`\n\
without a model argument show the same catalog as a numbered picker.\n";

/// Smallest accepted context window (one short chat prompt + its reply).
const MIN_CTX: usize = 256;

/// Largest accepted context window: a 1M-token KV cache is already enormous.
const MAX_CTX: usize = 1_048_576;

/// Options that consume the next argv entry as their value.
const VALUE_TAKING_FLAGS: &[&str] = &[
    "-p",
    "--prompt",
    "--system",
    "--host",
    "--port",
    "--ctx",
    "--max-tokens",
    "--temp",
    "--temperature",
    "--top-k",
    "--top-p",
    "--effort",
    "--version",
    // Legacy dev harness modes that read a value: without these, `--dev`
    // after e.g. `--encode-file` would be stripped as a global flag.
    "--tok",
    "--encode-file",
    "--decode-file",
];

/// Why a command failed, and the exit code it maps to.
///
/// Usage mistakes (`inkwell run --nope`) exit `2` so scripts can tell a bad
/// invocation apart from a failed run; failures after valid parsing exit `1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliError {
    /// The user quit an interactive picker: not a failure.
    Cancelled,
    /// Bad arguments, options, or subcommand spelling (exit code 2).
    Usage(String),
    /// A valid invocation that failed while running (exit code 1).
    Runtime(String),
}

impl CliError {
    pub(crate) fn usage(msg: impl Into<String>) -> Self {
        Self::Usage(msg.into())
    }

    pub(crate) fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    /// A picker/model error: quitting is not an error, everything else is.
    fn model(msg: String) -> Self {
        if msg == models::CANCELLED {
            Self::Cancelled
        } else {
            Self::Runtime(msg)
        }
    }

    pub(crate) const fn exit_code(&self) -> i32 {
        match self {
            Self::Cancelled => 0,
            Self::Usage(_) => 2,
            Self::Runtime(_) => 1,
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str(models::CANCELLED),
            Self::Usage(msg) | Self::Runtime(msg) => f.write_str(msg),
        }
    }
}

/// Plain `String` failures come from library code reached after parsing, so
/// `?` on them means a runtime failure (exit 1), never a usage failure.
impl From<String> for CliError {
    fn from(msg: String) -> Self {
        Self::Runtime(msg)
    }
}

/// Print `err` (unless the user simply cancelled) and exit with its code.
fn exit_with(err: &CliError) -> ! {
    let code = err.exit_code();
    if code != 0 {
        eprintln!("error: {err}");
        if code == 2 {
            eprintln!("Run 'inkwell --help' for usage.");
        }
    }
    std::process::exit(code)
}

/// Split the global `--dev` switch out of argv.
///
/// `--dev` is only the developer flag when it is *not* the value of a
/// preceding flag (`inkwell run m -p --dev` prompts with the literal `--dev`).
fn strip_dev_flag(args: Vec<String>) -> (Vec<String>, bool) {
    let mut rest = Vec::with_capacity(args.len());
    let mut dev = false;
    let mut previous_takes_value = false;
    for arg in args {
        if arg == "--dev" && !previous_takes_value {
            dev = true;
            continue;
        }
        previous_takes_value = VALUE_TAKING_FLAGS.contains(&arg.as_str());
        rest.push(arg);
    }
    (rest, dev)
}

/// Parse and bounds-check `--ctx`.
fn parse_ctx(v: &str) -> Result<usize, CliError> {
    let ctx: usize = v
        .parse()
        .map_err(|_| CliError::usage(format!("invalid ctx: {v}")))?;
    if ctx < MIN_CTX {
        return Err(CliError::usage(format!(
            "invalid ctx: {v} (minimum {MIN_CTX})"
        )));
    }
    if ctx > MAX_CTX {
        return Err(CliError::usage(format!(
            "invalid ctx: {v} (maximum {MAX_CTX})"
        )));
    }
    Ok(ctx)
}

/// Parse `--temp` / `--temperature`: finite and non-negative (`NaN`, `inf` and
/// negatives all collapse the sampler or invert it, so they are refused).
fn parse_temp(v: &str) -> Result<f32, CliError> {
    let temp: f32 = v
        .parse()
        .map_err(|_| CliError::usage(format!("invalid temp: {v}")))?;
    if !temp.is_finite() || temp < 0.0 {
        return Err(CliError::usage(format!(
            "invalid temp: {v} (must be finite and >= 0.0)"
        )));
    }
    Ok(temp)
}

/// Parse `--top-p`: the nucleus threshold is a probability, so `(0.0, 1.0]`.
fn parse_top_p(v: &str) -> Result<f32, CliError> {
    let top_p: f32 = v
        .parse()
        .map_err(|_| CliError::usage(format!("invalid top-p: {v}")))?;
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(CliError::usage(format!(
            "invalid top-p: {v} (must be finite and in (0.0, 1.0])"
        )));
    }
    Ok(top_p)
}

/// Parse `--max-tokens`: at least one token must be generated.
fn parse_max_tokens(v: &str) -> Result<usize, CliError> {
    let n: usize = v
        .parse()
        .map_err(|_| CliError::usage(format!("invalid max-tokens: {v}")))?;
    if n == 0 {
        return Err(CliError::usage(format!(
            "invalid max-tokens: {v} (minimum 1)"
        )));
    }
    Ok(n)
}

pub(crate) fn run_on_big_stack<F>(f: F) -> Result<(), String>
where
    F: FnOnce() -> Result<(), String> + Send + 'static,
{
    std::thread::Builder::new()
        .stack_size(512 * 1024 * 1024)
        .spawn(f)
        .map_err(|e| format!("failed to spawn worker thread: {e}"))?
        .join()
        .map_err(|_| "worker thread panicked".to_owned())?
}

fn next_val(args: &mut std::vec::IntoIter<String>, flag: &str) -> Result<String, CliError> {
    args.next()
        .ok_or_else(|| CliError::usage(format!("missing value for {flag}")))
}

/// Interpret a boolean env/config switch.
///
/// `None` means "not a recognised boolean", so a typo never silently flips a
/// feature on; the caller falls through to the next source.
fn truthy_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// `$XDG_CONFIG_HOME/inkwell/config.toml` (or `~/.config/inkwell/config.toml`).
fn config_path() -> Option<std::path::PathBuf> {
    std::env::var("XDG_CONFIG_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|d| std::path::PathBuf::from(d).join("inkwell/config.toml"))
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| std::path::PathBuf::from(h).join(".config/inkwell/config.toml"))
        })
}

/// Drop a trailing `#` comment, keeping `#` inside a quoted value.
///
/// `note = "a # b"` is a value, not a comment, so a plain `split('#')` would
/// corrupt it and (for a key that follows on the same line) hide a real setting.
fn strip_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        match quote {
            Some(q) => {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    quote = None;
                }
            }
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                '#' => return &line[..i],
                _ => {}
            },
        }
    }
    line
}

/// Unquote a TOML scalar so `dev = "true"` reads like `dev = true`.
fn unquote(value: &str) -> &str {
    let value = value.trim();
    for quote in ['"', '\''] {
        if let Some(inner) = value.strip_prefix(quote).and_then(|r| r.strip_suffix(quote)) {
            return inner;
        }
    }
    value
}

/// Profile-level developer switch, resolved in order: `INKWELL_DEV`,
/// `INKWELL_VERBOSE`, then a *top-level* `dev = true` / `verbose = true` in the
/// config file.
///
/// Keys inside a `[section]` configure that command, not the CLI: `[serve]` with
/// `dev = true` must not turn on `inkwell run` diagnostics.
fn dev_enabled_from(dev: Option<&str>, verbose: Option<&str>, config: &str) -> bool {
    for raw in [dev, verbose].into_iter().flatten() {
        if let Some(on) = truthy_flag(raw) {
            return on;
        }
    }
    // A section runs until the next header, so everything after the first one is
    // command-scoped; only keys seen before it are profile-level.
    let mut in_section = false;
    for raw in config.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            in_section = true;
            continue;
        }
        if in_section {
            continue;
        }
        if let Some((key, val)) = line.split_once('=') {
            let key = key.trim();
            if (key == "dev" || key == "verbose") && truthy_flag(unquote(val)) == Some(true) {
                return true;
            }
        }
    }
    false
}

/// Resolve `INKWELL_DEV` / `INKWELL_VERBOSE` / `config.toml` once per process.
///
/// The interactive menu asks on every action, so an uncached lookup re-read the
/// config file in a loop. Environment and config are fixed for a run, so the
/// first answer stands.
fn env_dev_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        let dev = std::env::var("INKWELL_DEV").ok();
        let verbose = std::env::var("INKWELL_VERBOSE").ok();
        let config = config_path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_default();
        dev_enabled_from(dev.as_deref(), verbose.as_deref(), &config)
    })
}

/// The global developer-diagnostics switch.
///
/// A named enum instead of a bare `bool` parameter: `DevMode::On` says what the
/// argument means at the call site, and a `bool` cannot grow a third mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DevMode {
    /// Normal, user-facing output.
    Off,
    /// `--dev`, `-v`/`--verbose`, `INKWELL_DEV`, or `dev = true` in the config.
    On,
}

impl DevMode {
    /// `On` when either the flag or the environment/config turned it on.
    fn or_env(self) -> Self {
        if self == Self::On || env_dev_enabled() {
            Self::On
        } else {
            Self::Off
        }
    }

    const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }
}

/// Print the soft vision-tower banner for a freshly chosen model.
fn note_vision(chosen: &models::ModelChoice) {
    if chosen.vision_enabled {
        eprintln!("inkwell: vision tower = ON (soft flag; text-only inference active in v0.1)");
    }
}

/// Run the interactive `inkwell` menu on the large-stack worker thread so a loaded
/// `Engine` can stay resident across `chat <-> serve` switches and quietly unload
/// after 4 seconds of idle time at the menu.
fn interactive_launcher(dev_mode: DevMode) -> Result<(), String> {
    use std::io::{self, IsTerminal};
    if !io::stdin().is_terminal() {
        print!("{HELP_TEXT}");
        return Ok(());
    }
    run_on_big_stack(move || interactive_launcher_inner(dev_mode))
}

fn read_menu_line_with_idle_unload(
    warm: &mut Option<(String, engine::Engine)>,
    idle_limit: std::time::Duration,
) -> Result<Option<String>, String> {
    use std::io::{self, BufRead};
    use std::time::Instant;

    #[cfg(unix)]
    {
        let start = Instant::now();
        loop {
            if warm.is_some() && start.elapsed() >= idle_limit {
                *warm = None;
            }
            let mut pfd = libc::pollfd {
                fd: 0,
                events: libc::POLLIN,
                revents: 0,
            };
            let timeout = if warm.is_some() { 200 } else { -1 };
            let ready = unsafe { libc::poll(std::ptr::from_mut(&mut pfd), 1, timeout) };
            if ready < 0 {
                let err = io::Error::last_os_error();
                // A signal (^Z, SIGWINCH, a profiling timer) is not a reason to
                // leave the menu: retry the wait.
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("failed to wait for input: {err}"));
            }
            if ready == 0 {
                // Idle timeout: loop back to re-check the unload deadline.
                continue;
            }
            if (pfd.revents & libc::POLLIN) != 0 {
                let mut line = String::new();
                let n = io::stdin()
                    .lock()
                    .read_line(&mut line)
                    .map_err(|e| format!("failed to read input: {e}"))?;
                if n == 0 {
                    return Ok(None);
                }
                return Ok(Some(line));
            }
            // Closed/errored stdin: report EOF instead of spinning on a
            // poll that keeps returning POLLHUP forever.
            if (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
                return Ok(None);
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (warm, idle_limit);
        let mut line = String::new();
        let n = io::stdin()
            .lock()
            .read_line(&mut line)
            .map_err(|e| format!("failed to read input: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(line))
    }
}

/// Reuse the warm engine, or pick a model and load it at the menu's fixed 4096 ctx.
fn warm_or_load(
    warm: &mut Option<(String, engine::Engine)>,
    label: &str,
) -> Result<(String, engine::Engine), String> {
    if let Some(entry) = warm.take() {
        return Ok(entry);
    }
    let chosen = models::select_or_download_model()?;
    note_vision(&chosen);
    eprintln!("inkwell {label}: loading {} (ctx=4096)...", chosen.path);
    let eng = engine::Engine::load(&chosen.path, 4096)?;
    Ok((chosen.path, eng))
}

fn interactive_launcher_inner(dev_mode: DevMode) -> Result<(), String> {
    use std::io::{self, IsTerminal, Write};
    use std::time::Duration;

    let tty = io::stdout().is_terminal();
    let (bold, cyan, dim, reset) = (
        cli_ui::ansi::color(tty, cli_ui::ansi::BOLD),
        cli_ui::ansi::color(tty, cli_ui::ansi::CYAN),
        cli_ui::ansi::color(tty, cli_ui::ansi::DIM),
        cli_ui::ansi::color(tty, cli_ui::ansi::RESET),
    );

    let mut warm: Option<(String, engine::Engine)> = None;

    loop {
        println!(
            "\n{bold}{cyan}inkwell {}{reset}  {dim}EXL3 inference engine{reset}\n",
            env!("CARGO_PKG_VERSION")
        );
        println!("  {cyan}[1]{reset} {bold}serve{reset}    {dim}OpenAI-compatible HTTP/SSE server (http://127.0.0.1:8080/v1){reset}");
        println!("  {cyan}[2]{reset} {bold}chat{reset}     {dim}Interactive multi-turn terminal chat{reset}");
        println!("  {cyan}[3]{reset} {bold}models{reset}   {dim}List local EXL3 models & Hugging Face presets{reset}");
        println!("  {dim}[q] quit{reset}\n");

        print!("{bold}Choose an action [1-3] (default 1, q=quit):{reset} ");
        let _ = io::stdout().flush();

        let Some(line) = read_menu_line_with_idle_unload(&mut warm, Duration::from_secs(4))? else {
            return Ok(());
        };

        match line.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "serve" => {
                inkwell_run::runner::set_verbose(dev_mode.or_env().is_on());
                let (model_path, mut eng) = warm_or_load(&mut warm, "serve")?;
                let serve_opts = server::ServeOpts {
                    model: model_path.clone(),
                    host: "127.0.0.1".to_owned(),
                    port: 8080,
                    ctx: 4096,
                    default_effort: "none".to_owned(),
                };
                // A busy port or a dropped client is not a reason to quit the
                // menu: report it and keep the loaded engine warm.
                match server::run_server_with_engine(&mut eng, &serve_opts) {
                    Ok(()) => eprintln!("serve stopped."),
                    Err(e) => eprintln!("serve failed: {e}\nBack at the menu."),
                }
                warm = Some((model_path, eng));
            }
            "2" | "chat" => {
                inkwell_run::runner::set_verbose(dev_mode.or_env().is_on());
                let (model_path, mut eng) = warm_or_load(&mut warm, "chat")?;
                let chat_opts = cli_ui::CliRunOpts {
                    model: model_path.clone(),
                    ..cli_ui::CliRunOpts::default()
                };
                cli_ui::run_chat_with_engine(&mut eng, &chat_opts)?;
                warm = Some((model_path, eng));
            }
            "3" | "models" => {
                models::print_model_catalog();
            }
            "q" | "quit" | "exit" => return Ok(()),
            _ => println!("Enter 1 (serve), 2 (chat), 3 (models), or q."),
        }
    }
}

/// Split `--flag=value` into its parts, leaving anything else whole.
///
/// `--ctx=4096` and `--ctx 4096` then take the same path, and a positional model
/// path that happens to contain `=` is never split.
fn split_inline_value(raw: String) -> (String, Option<String>) {
    if raw.starts_with("--") {
        if let Some((name, value)) = raw.split_once('=') {
            return (name.to_owned(), Some(value.to_owned()));
        }
    }
    (raw, None)
}

/// The argv cursor shared by every option parser.
///
/// It remembers the value attached with `=` to the flag it just yielded, so a
/// value-taking flag accepts `--flag=value` and `--flag value` alike without
/// each parser handling both spellings.
pub(crate) struct Argv {
    args: std::vec::IntoIter<String>,
    inline: Option<String>,
}

impl Argv {
    pub(crate) fn new(args: std::vec::IntoIter<String>) -> Self {
        Self { args, inline: None }
    }

    /// The next flag name, with any `=value` split off into `self.inline`.
    pub(crate) fn advance(&mut self) -> Option<String> {
        let raw = self.args.next()?;
        let (name, inline) = split_inline_value(raw);
        self.inline = inline;
        Some(name)
    }

    /// The value for `flag`: attached with `=`, or the following argv entry.
    pub(crate) fn value(&mut self, flag: &str) -> Result<String, CliError> {
        match self.inline.take() {
            Some(value) => Ok(value),
            None => next_val(&mut self.args, flag),
        }
    }

    /// Refuse `--flag=value` on a switch, which never takes a value.
    pub(crate) fn no_value(&mut self, flag: &str) -> Result<(), CliError> {
        if self.inline.take().is_some() {
            return Err(CliError::usage(format!(
                "option {flag} does not take a value"
            )));
        }
        Ok(())
    }
}

/// A flag accepted by every subcommand that runs a model.
///
/// `serve`, `chat`, and `run` share `-h`/`--help`, `-v`/`--verbose`, `--ctx`,
/// and `--effort`; parsing them once keeps the four in step across commands.
enum SharedFlag {
    /// `-h` / `--help`.
    Help,
    /// `-v` / `--verbose`.
    Verbose,
    /// `--ctx <tokens>`, already bounds-checked.
    Ctx(usize),
    /// `--effort <level>`, already validated.
    Effort(String),
}

impl SharedFlag {
    /// Parse one shared flag, or `None` when `arg` belongs to the caller.
    fn parse(arg: &str, argv: &mut Argv) -> Result<Option<Self>, CliError> {
        let flag = match arg {
            "-h" | "--help" => Self::Help,
            // `--dev` was already split out globally by `strip_dev_flag`.
            "-v" | "--verbose" => Self::Verbose,
            "--ctx" => Self::Ctx(parse_ctx(&argv.value("--ctx")?)?),
            "--effort" => {
                let v = argv.value("--effort")?;
                chat_template::parse_effort(Some(&v)).map_err(CliError::usage)?;
                Self::Effort(v)
            }
            _ => return Ok(None),
        };
        // A shared flag consumed its own value above; anything still attached
        // means the user wrote `--help=1` and meant something else.
        argv.no_value(arg)?;
        Ok(Some(flag))
    }
}

/// Values set by the flags every model-running subcommand shares.
#[derive(Debug, Default)]
struct Shared {
    /// `-v` / `--verbose` / `--dev`.
    verbose: bool,
    /// `--ctx <tokens>`, when given.
    ctx: Option<usize>,
    /// `--effort <level>`, when given.
    effort: Option<String>,
}

/// The first positional argument names the model; a second one is a usage error.
fn set_model_positional(model: &mut Option<String>, arg: &str) -> Result<(), CliError> {
    if model.is_some() {
        return Err(CliError::usage(format!(
            "unexpected extra positional argument: {arg}"
        )));
    }
    *model = Some(arg.to_owned());
    Ok(())
}

fn unknown_option(cmd: &str, arg: &str) -> CliError {
    CliError::usage(format!("unknown option for {cmd}: {arg}"))
}

/// Every subcommand, so a typo can be answered with "did you mean ...?".
const SUBCOMMANDS: &[&str] = &["serve", "chat", "run", "models", "update", "help"];

/// Levenshtein distance: how many single-character edits turn `a` into `b`.
///
/// The typo hint only needs short strings, so the quadratic table is fine.
fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    // `row[j]` is the distance between the prefix of `a` seen so far and `b[..j]`.
    let mut row: Vec<usize> = (0..=b_chars.len()).collect();
    for (i, a_ch) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, b_ch) in b_chars.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = if a_ch == *b_ch {
                diagonal
            } else {
                1 + diagonal.min(above).min(row[j])
            };
            diagonal = above;
        }
    }
    row[b_chars.len()]
}

/// The subcommand closest to `arg` within a small edit budget.
///
/// Two edits is enough for the usual transposition typo (`caht`, `modles`) while
/// staying short of matching an unrelated model name.
fn suggest_subcommand(arg: &str) -> Option<&'static str> {
    let budget = if arg.chars().count() <= 2 { 1 } else { 2 };
    SUBCOMMANDS
        .iter()
        .map(|cmd| (*cmd, edit_distance(arg, cmd)))
        .filter(|(_, distance)| *distance <= budget)
        .min_by_key(|(_, distance)| *distance)
        .map(|(cmd, _)| cmd)
}

/// Whether a first argument was meant as a model file or directory.
fn looks_like_model_path(arg: &str) -> bool {
    // The host filesystem may be case-insensitive, so a `.GGUF` file is still a
    // model; compare against a lowercased copy rather than the raw bytes.
    let lower = arg.to_ascii_lowercase();
    arg.contains('/')
        || lower.contains(".safetensors.index.json")
        || std::path::Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext == "gguf" || ext == "safetensors")
}

/// Error for a first argument that is neither a subcommand nor a file on disk.
///
/// A path-shaped argument gets "model path not found" rather than "unknown
/// command", and a near miss of a subcommand gets a spelling hint.
fn unknown_command(arg: &str) -> CliError {
    if looks_like_model_path(arg) {
        return CliError::usage(format!("model path not found: {arg}"));
    }
    match suggest_subcommand(arg) {
        Some(cmd) => CliError::usage(format!("unknown command '{arg}'; did you mean '{cmd}'?")),
        None => CliError::usage(format!("unknown command '{arg}'")),
    }
}

/// Print the version line, refusing extra arguments the way `models` does.
fn print_version(args: &mut std::vec::IntoIter<String>) -> Result<(), CliError> {
    if let Some(extra) = args.next() {
        return Err(CliError::usage(format!(
            "unexpected argument for 'inkwell --version': {extra}"
        )));
    }
    println!("inkwell {}", env!("CARGO_PKG_VERSION"));
    Ok(())
}

/// `-v` / `--verbose` on its own is an option without a command to apply to.
fn bare_verbose_error() -> CliError {
    CliError::usage(
        "-v/--verbose is an option, not a command; try 'inkwell serve -v', 'inkwell chat -v', or 'inkwell --help'",
    )
}

/// What `inkwell models` was asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelsRequest {
    /// List installed models and downloadable presets.
    Catalog,
    /// `-h` / `--help`: print usage instead of scanning the model directory.
    Help,
}

/// Parse `inkwell models` arguments (it takes no options besides `--help`).
fn parse_models_args(mut args: std::vec::IntoIter<String>) -> Result<ModelsRequest, CliError> {
    match args.next().as_deref() {
        None => Ok(ModelsRequest::Catalog),
        Some("-h" | "--help") => match args.next() {
            Some(extra) => Err(CliError::usage(format!(
                "unexpected argument after 'inkwell models --help': {extra}"
            ))),
            None => Ok(ModelsRequest::Help),
        },
        Some(extra) => Err(CliError::usage(format!(
            "unexpected argument for 'inkwell models': {extra}"
        ))),
    }
}

/// Walk the argv of a subcommand that takes a model.
///
/// The shared flags, the single model positional, and the unknown-option error
/// live here once; `own` sees only the command's remaining arguments and returns
/// `false` for anything it does not recognise. `Ok(None)` means `--help` ran.
fn parse_model_argv(
    mut argv: Argv,
    cmd: &str,
    dev_flag: DevMode,
    own: &mut impl FnMut(&str, &mut Argv) -> Result<bool, CliError>,
) -> Result<Option<(Option<String>, Shared)>, CliError> {
    let mut model: Option<String> = None;
    let mut shared = Shared {
        verbose: dev_flag.or_env().is_on(),
        ..Shared::default()
    };
    while let Some(arg) = argv.advance() {
        if let Some(flag) = SharedFlag::parse(&arg, &mut argv)? {
            match flag {
                SharedFlag::Help => {
                    print!("{HELP_TEXT}");
                    return Ok(None);
                }
                SharedFlag::Verbose => shared.verbose = true,
                SharedFlag::Ctx(ctx) => shared.ctx = Some(ctx),
                SharedFlag::Effort(effort) => shared.effort = Some(effort),
            }
            continue;
        }
        if own(&arg, &mut argv)? {
            continue;
        }
        match arg.as_str() {
            other if other.starts_with('-') => return Err(unknown_option(cmd, other)),
            other => set_model_positional(&mut model, other)?,
        }
    }
    Ok(Some((model, shared)))
}

/// Parse `--port`: a bind port must fit in `u16`.
fn parse_port(v: &str) -> Result<u16, CliError> {
    v.parse()
        .map_err(|_| CliError::usage(format!("invalid port: {v}")))
}

/// Parse `--host`: a non-empty bind address with no whitespace in it.
///
/// A host with a space cannot resolve, so it is a typo (a quoted option value
/// swallowed the next argument) and must fail before a socket is created.
fn parse_host(v: &str) -> Result<String, CliError> {
    if v.is_empty() || v.chars().any(char::is_whitespace) {
        return Err(CliError::usage(format!(
            "invalid host: {v:?} (must be a non-empty address with no whitespace)"
        )));
    }
    Ok(v.to_owned())
}

/// The model named on the command line, or the interactive picker (which may
/// download gigabytes).
fn resolve_model(model: Option<String>) -> Result<String, CliError> {
    if let Some(m) = model {
        return Ok(m);
    }
    let chosen = models::select_or_download_model().map_err(CliError::model)?;
    note_vision(&chosen);
    Ok(chosen.path)
}

fn parse_serve_and_run(
    args: std::vec::IntoIter<String>,
    dev_flag: DevMode,
) -> Result<(), CliError> {
    let mut opts = server::ServeOpts {
        model: String::new(),
        host: "127.0.0.1".to_owned(),
        port: 8080,
        ctx: 4096,
        default_effort: "none".to_owned(),
    };
    let parsed = parse_model_argv(Argv::new(args), "serve", dev_flag, &mut |arg, argv| {
        match arg {
            "--host" => opts.host = parse_host(&argv.value("--host")?)?,
            "--port" => opts.port = parse_port(&argv.value("--port")?)?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    let Some((model, shared)) = parsed else {
        return Ok(());
    };
    if let Some(ctx) = shared.ctx {
        opts.ctx = ctx;
    }
    if let Some(effort) = shared.effort {
        opts.default_effort = effort;
    }
    inkwell_run::runner::set_verbose(shared.verbose);
    opts.model = resolve_model(model)?;
    run_on_big_stack(move || server::run_server(&opts).map(|_| ())).map_err(CliError::runtime)
}


/// `inkwell run` needs a prompt: refuse before a multi-GB model download starts.
fn check_run_prompt(cmd: &str, opts: &cli_ui::CliRunOpts) -> Result<(), CliError> {
    if cmd == "run" && opts.prompt.is_none() {
        return Err(CliError::usage(
            "missing required option -p/--prompt for 'inkwell run'",
        ));
    }
    Ok(())
}

/// Parse `chat` / `run` options. `Ok(None)` means `--help` was printed and the
/// caller should exit successfully.
fn parse_cli_opts(
    args: std::vec::IntoIter<String>,
    cmd: &str,
    dev_flag: DevMode,
) -> Result<Option<cli_ui::CliRunOpts>, CliError> {
    let mut opts = cli_ui::CliRunOpts::default();
    let parsed = parse_model_argv(Argv::new(args), cmd, dev_flag, &mut |arg, argv| {
        match arg {
            "-p" | "--prompt" => {
                if cmd == "chat" {
                    return Err(CliError::usage(format!(
                        "option {arg} is only valid for 'inkwell run', not 'inkwell chat'"
                    )));
                }
                opts.prompt = Some(argv.value(arg)?);
            }
            "--system" => opts.system = Some(argv.value("--system")?),
            "--max-tokens" => opts.max_tokens = parse_max_tokens(&argv.value("--max-tokens")?)?,
            "--temp" | "--temperature" => opts.temperature = parse_temp(&argv.value(arg)?)?,
            "--top-p" => opts.top_p = parse_top_p(&argv.value("--top-p")?)?,
            "--top-k" => {
                let v = argv.value("--top-k")?;
                opts.top_k = v
                    .parse()
                    .map_err(|_| CliError::usage(format!("invalid top-k: {v}")))?;
            }
            "--raw" => {
                argv.no_value("--raw")?;
                if cmd == "chat" {
                    return Err(CliError::usage(
                        "option --raw is only valid for 'inkwell run', not 'inkwell chat'",
                    ));
                }
                opts.raw = true;
            }
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    let Some((model, shared)) = parsed else {
        return Ok(None);
    };
    if let Some(ctx) = shared.ctx {
        opts.ctx = ctx;
    }
    if let Some(effort) = shared.effort {
        opts.effort = effort;
    }
    inkwell_run::runner::set_verbose(shared.verbose);
    // Validate the prompt before the model picker, which may download gigabytes.
    check_run_prompt(cmd, &opts)?;
    opts.model = resolve_model(model)?;
    Ok(Some(opts))
}

/// Parse and execute `chat` / `run`. `--help` prints usage and exits cleanly.
fn run_chat_or_run(
    args: std::vec::IntoIter<String>,
    cmd: &'static str,
    dev_flag: DevMode,
) -> Result<(), CliError> {
    let Some(opts) = parse_cli_opts(args, cmd, dev_flag)? else {
        return Ok(());
    };
    run_on_big_stack(move || {
        if cmd == "chat" {
            cli_ui::run_chat(&opts).map(|_| ())
        } else {
            cli_ui::run_oneshot(&opts)
        }
    })
    .map_err(CliError::runtime)
}

fn main() {
    let (raw_args, dev_flag) = strip_dev_flag(std::env::args().skip(1).collect());
    let dev = if dev_flag { DevMode::On } else { DevMode::Off };
    let mut args = raw_args.into_iter();
    let Some(first) = args.next() else {
        if let Err(e) = interactive_launcher(dev) {
            exit_with(&CliError::model(e));
        }
        return;
    };
    match first.as_str() {
        "-h" | "--help" | "help" => {
            print!("{HELP_TEXT}");
            return;
        }
        "-V" | "--version" => {
            if let Err(e) = print_version(&mut args) {
                exit_with(&e);
            }
            return;
        }
        "-v" | "--verbose" => exit_with(&bare_verbose_error()),
        "models" => {
            match parse_models_args(args) {
                Ok(ModelsRequest::Catalog) => models::print_model_catalog(),
                Ok(ModelsRequest::Help) => print!("{MODELS_HELP}"),
                Err(e) => exit_with(&e),
            }
            return;
        }
        "update" => {
            if let Err(e) = update::run_update(args) {
                exit_with(&e);
            }
            return;
        }
        "serve" => {
            if let Err(e) = parse_serve_and_run(args, dev) {
                exit_with(&e);
            }
            return;
        }
        "chat" => {
            if let Err(e) = run_chat_or_run(args, "chat", dev) {
                exit_with(&e);
            }
            return;
        }
        "run" => {
            if let Err(e) = run_chat_or_run(args, "run", dev) {
                exit_with(&e);
            }
            return;
        }
        _ => {}
    }

    let path = first;
    // Anything that is not a known subcommand must be a model path on disk.
    // A typo'd subcommand exits cleanly instead of panicking inside GgufFile::open.
    if !std::path::Path::new(&path).exists() {
        exit_with(&unknown_command(&path));
    }
    if let Err(e) = dev::run_legacy(path, args) {
        exit_with(&e);
    }
}

/// Test-only helpers shared by the modules in this binary.
#[cfg(test)]
pub(crate) mod test_support {
    /// A scratch directory under `std::env::temp_dir()` that deletes itself.
    ///
    /// Tests used to repeat the create/`remove_dir_all` boilerplate, and every
    /// early `expect` failure leaked the directory. A guard removes it on drop,
    /// panic included.
    pub(crate) struct TempDir(std::path::PathBuf);

    impl TempDir {
        /// A fresh directory named after `tag`, unique per process/thread/call.
        pub(crate) fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "inkwell-test-{tag}-{}-{:?}-{}",
                std::process::id(),
                std::thread::current().id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create test temp dir");
            Self(dir)
        }
    }

    impl std::ops::Deref for TempDir {
        type Target = std::path::Path;

        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    // Generic `P: AsRef<Path>` callers (`fs::read_dir`) do not use `Deref`.
    impl AsRef<std::path::Path> for TempDir {
        fn as_ref(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        bare_verbose_error, check_run_prompt, dev_enabled_from, parse_cli_opts, parse_ctx,
        parse_host, parse_max_tokens, parse_models_args, parse_serve_and_run, parse_temp,
        parse_top_p, print_version, strip_dev_flag, truthy_flag, unknown_command, CliError, DevMode,
        ModelsRequest, HELP_TEXT, MAX_CTX, MIN_CTX, MODELS_HELP,
    };
    use crate::cli_ui::CliRunOpts;
    use crate::models;

    fn argv(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    fn iter(list: &[&str]) -> std::vec::IntoIter<String> {
        argv(list).into_iter()
    }

    #[test]
    fn help_text_reports_the_binary_version() {
        assert!(
            HELP_TEXT.starts_with(concat!("inkwell ", env!("CARGO_PKG_VERSION"), " ")),
            "help banner version must match -V: {HELP_TEXT}"
        );
        assert!(HELP_TEXT.contains("xhigh"), "help must document xhigh effort");
        assert!(HELP_TEXT.contains("--dev"), "help must document --dev");
    }

    #[test]
    fn dev_flag_is_kept_when_it_is_a_flag_value() {
        // `-p --dev` means "prompt that literally says --dev".
        let (rest, dev) = strip_dev_flag(argv(&["run", "m.gguf", "-p", "--dev"]));
        assert!(!dev);
        assert_eq!(rest, ["run", "m.gguf", "-p", "--dev"]);

        // Same for --system, and a trailing real --dev is still the dev flag.
        let (rest, dev) = strip_dev_flag(argv(&["serve", "--system", "--dev", "--dev"]));
        assert!(dev);
        assert_eq!(rest, ["serve", "--system", "--dev"]);

        // A standalone --dev before flags is stripped.
        let (rest, dev) = strip_dev_flag(argv(&["chat", "--dev", "--ctx", "4096"]));
        assert!(dev);
        assert_eq!(rest, ["chat", "--ctx", "4096"]);
    }

    #[test]
    fn dev_mode_value_flags_do_not_swallow_dev() {
        // --encode-file takes a value, so the first --dev is a file name and the
        // second one is the global switch.
        let (rest, dev) = strip_dev_flag(argv(&["m", "--encode-file", "--dev", "--dev"]));
        assert!(dev);
        assert_eq!(rest, ["m", "--encode-file", "--dev"]);

        for flag in ["--tok", "--decode-file"] {
            let (rest, dev) = strip_dev_flag(argv(&["m", flag, "--dev", "--dev"]));
            assert!(dev, "{flag} must not swallow the global --dev");
            assert_eq!(rest, ["m", flag, "--dev"], "{flag}");
        }
    }

    #[test]
    fn usage_errors_exit_2_and_runtime_errors_exit_1() {
        assert_eq!(CliError::usage("bad flag").exit_code(), 2);
        assert_eq!(CliError::runtime("boom").exit_code(), 1);
        assert_eq!(CliError::Cancelled.exit_code(), 0);
        assert_eq!(
            CliError::model(models::CANCELLED.to_owned()).exit_code(),
            0,
            "quitting the picker is not an error"
        );
        assert_eq!(CliError::model("disk on fire".to_owned()).exit_code(), 1);
        assert_eq!(CliError::from("library failure".to_owned()).exit_code(), 1);
    }

    #[test]
    fn ctx_bounds_are_enforced_at_parse_time() {
        assert!(parse_ctx("255").is_err());
        assert!(parse_ctx("nope").is_err());
        assert_eq!(parse_ctx("256").expect("minimum ctx"), MIN_CTX);
        assert_eq!(parse_ctx("4096").expect("default ctx"), 4096);
        assert_eq!(
            parse_ctx(&MAX_CTX.to_string()).expect("maximum ctx"),
            MAX_CTX
        );
        let err = parse_ctx(&(MAX_CTX + 1).to_string()).expect_err("ctx above maximum");
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains("maximum"), "got: {err}");
    }

    #[test]
    fn numeric_options_are_range_checked() {
        assert!(parse_temp("0").expect("greedy temp").abs() < f32::EPSILON);
        assert!((parse_temp("0.8").expect("sampled temp") - 0.8).abs() < 1e-6);
        for bad in ["-0.1", "inf", "-inf", "nan", "hot"] {
            let err = parse_temp(bad).expect_err("bad temp must be rejected");
            assert_eq!(err.exit_code(), 2, "{bad}");
        }

        assert!((parse_top_p("1").expect("full nucleus") - 1.0).abs() < f32::EPSILON);
        for bad in ["0", "0.0", "1.01", "-0.5", "inf", "nan"] {
            let err = parse_top_p(bad).expect_err("bad top-p must be rejected");
            assert_eq!(err.exit_code(), 2, "{bad}");
        }

        assert_eq!(parse_max_tokens("1").expect("one token"), 1);
        let err = parse_max_tokens("0").expect_err("zero max-tokens");
        assert_eq!(err.exit_code(), 2);

        // The same checks run through the real option parser.
        let err = parse_cli_opts(iter(&["m.gguf", "--top-p", "0"]), "run", DevMode::Off)
            .expect_err("--top-p 0 must fail while parsing");
        assert_eq!(err.exit_code(), 2);
    }

    #[test]
    fn run_without_prompt_fails_before_model_selection() {
        // A busy or empty model directory would make the picker download GBs;
        // the missing prompt must be reported first.
        let err = parse_cli_opts(iter(&["m.gguf"]), "run", DevMode::Off)
            .expect_err("run without -p must fail");
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains("-p/--prompt"), "got: {err}");

        let opts = CliRunOpts::default();
        assert!(check_run_prompt("chat", &opts).is_ok(), "chat needs no prompt");
        assert!(check_run_prompt("run", &opts).is_err());

        // With a prompt the parse succeeds and never touches the model dir
        // because the model was given explicitly.
        let parsed = parse_cli_opts(iter(&["m.gguf", "-p", "hi"]), "run", DevMode::Off)
            .expect("run with prompt")
            .expect("help was not requested");
        assert_eq!(parsed.model, "m.gguf");
    }

    #[test]
    fn help_flag_returns_cleanly_instead_of_exiting() {
        let parsed = parse_cli_opts(iter(&["m.gguf", "--help"]), "run", DevMode::Off)
            .expect("--help is not an error");
        assert!(parsed.is_none(), "--help must not build options");
    }

    #[test]
    fn chat_rejects_prompt_and_raw_options() {
        for flag in ["-p", "--prompt"] {
            let err = parse_cli_opts(iter(&["m.gguf", flag, "hi"]), "chat", DevMode::Off)
                .expect_err("chat must reject prompt flags");
            assert_eq!(err.exit_code(), 2);
            assert_eq!(
                err.to_string(),
                format!("option {flag} is only valid for 'inkwell run', not 'inkwell chat'")
            );
        }
        let err = parse_cli_opts(iter(&["m.gguf", "--raw"]), "chat", DevMode::Off)
            .expect_err("chat must reject --raw");
        assert_eq!(err.exit_code(), 2);
        assert_eq!(
            err.to_string(),
            "option --raw is only valid for 'inkwell run', not 'inkwell chat'"
        );
        let opts = parse_cli_opts(iter(&["m.gguf", "-p", "hi"]), "run", DevMode::Off)
            .expect("run prompt")
            .expect("help was not requested");
        assert_eq!(opts.prompt.as_deref(), Some("hi"));
    }

    #[test]
    fn extra_positional_argument_is_not_reported_as_an_unknown_flag() {
        let err = parse_cli_opts(iter(&["m.gguf", "second.gguf"]), "run", DevMode::Off)
            .expect_err("extra positional");
        assert_eq!(err.to_string(), "unexpected extra positional argument: second.gguf");

        let err = parse_cli_opts(iter(&["m.gguf", "--nope"]), "run", DevMode::Off)
            .expect_err("unknown flag");
        assert_eq!(err.to_string(), "unknown option for run: --nope");
        assert_eq!(err.exit_code(), 2);
    }

    #[test]
    fn invalid_effort_is_rejected_before_model_load() {
        let err = parse_cli_opts(iter(&["m.gguf", "--effort", "bogus"]), "run", DevMode::Off)
            .expect_err("bad effort");
        assert!(err.to_string().contains("unknown reasoning_effort"), "got: {err}");
        assert_eq!(err.exit_code(), 2);
    }

    #[test]
    fn dev_env_zero_and_false_mean_disabled() {
        for off in ["0", "false", "FALSE", "No", "off", " 0 "] {
            assert!(
                !dev_enabled_from(Some(off), None, "dev = true"),
                "{off:?} must win over the config file and disable dev mode"
            );
        }
        for on in ["1", "true", "TRUE", "yes", "on"] {
            assert!(dev_enabled_from(Some(on), None, ""), "{on:?} must enable dev");
            assert!(dev_enabled_from(None, Some(on), ""), "{on:?} via INKWELL_VERBOSE");
        }
        // Unrecognised values fall through to the next source.
        assert!(!dev_enabled_from(Some("garbage"), None, ""));
        assert!(dev_enabled_from(Some("garbage"), None, "dev = true"));
        assert!(dev_enabled_from(None, None, "verbose = true  # comment"));
        assert!(!dev_enabled_from(None, None, "dev = false"));
        assert!(!dev_enabled_from(None, None, ""));
        assert_eq!(truthy_flag("On"), Some(true));
        assert_eq!(truthy_flag("OFF"), Some(false));
        assert_eq!(truthy_flag("maybe"), None);
    }

    #[test]
    fn help_text_documents_every_supported_option() {
        for needle in [
            "--top-k",
            "0 = off",
            "-v, --verbose",
            "--check",
            "--rollback",
            "--refresh-wrapper",
            "--version <tag>",
        ] {
            assert!(HELP_TEXT.contains(needle), "help must document {needle:?}");
        }
    }

    #[test]
    fn serve_options_are_validated_at_parse_time() {
        // Port overflow: 65535 is the largest u16, so 65536 cannot bind.
        let err = parse_serve_and_run(iter(&["m.gguf", "--port", "65536"]), DevMode::Off)
            .expect_err("--port above u16 must be rejected");
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains("invalid port: 65536"), "got: {err}");
        assert!(
            parse_serve_and_run(iter(&["m.gguf", "--port", "nope"]), DevMode::Off).is_err(),
            "a non-numeric port must be rejected"
        );

        // Every value-taking option reports a missing value instead of using "".
        let err = parse_serve_and_run(iter(&["m.gguf", "--host"]), DevMode::Off)
            .expect_err("--host without a value");
        assert_eq!(err.to_string(), "missing value for --host");

        // `--raw` is run-only, so serve must not silently accept it.
        let err = parse_serve_and_run(iter(&["m.gguf", "--raw"]), DevMode::Off)
            .expect_err("serve must reject --raw");
        assert_eq!(err.to_string(), "unknown option for serve: --raw");

        // A second positional names the offending argument.
        let err = parse_serve_and_run(iter(&["m.gguf", "extra.gguf"]), DevMode::Off)
            .expect_err("extra positional");
        assert_eq!(
            err.to_string(),
            "unexpected extra positional argument: extra.gguf"
        );

        // `--ctx` keeps the shared bounds check.
        let err = parse_serve_and_run(iter(&["m.gguf", "--ctx", "1"]), DevMode::Off)
            .expect_err("ctx below the minimum");
        assert_eq!(err.exit_code(), 2);

        // `--help` prints usage and returns instead of binding a socket.
        assert!(parse_serve_and_run(iter(&["m.gguf", "--help"]), DevMode::Off).is_ok());
    }

    #[test]
    fn invalid_update_arguments_are_usage_errors() {
        // A user-typed tag that would escape versions/<tag> must exit 2 like any
        // other bad argument, before any network access or filesystem write.
        let err = crate::update::run_update(iter(&["--version", "../bad"]))
            .expect_err("a path-like tag must be rejected");
        assert_eq!(err.exit_code(), 2, "got: {err}");
        assert!(err.to_string().contains("unsafe release tag"), "got: {err}");

        let err = crate::update::run_update(iter(&["--version", "--rollback"]))
            .expect_err("a tag starting with '-' must be rejected");
        assert_eq!(err.exit_code(), 2, "got: {err}");
        assert!(
            err.to_string().contains("invalid value for --version"),
            "got: {err}"
        );

        let err = crate::update::run_update(iter(&["--check", "--rollback"]))
            .expect_err("two actions must be rejected");
        assert_eq!(err.exit_code(), 2, "got: {err}");
        assert!(err.to_string().contains("mutually exclusive"), "got: {err}");

        let err = crate::update::run_update(iter(&["--nope"])).expect_err("unknown option");
        assert_eq!(err.exit_code(), 2);
        assert_eq!(err.to_string(), "unknown option for update: --nope");

        let err = crate::update::run_update(iter(&["--version"])).expect_err("missing tag");
        assert_eq!(err.to_string(), "missing value for --version");

        // `--help` is not an error and performs no work.
        assert!(crate::update::run_update(iter(&["--help"])).is_ok());
    }

    #[test]
    fn options_accept_the_equals_spelling() {
        // chat / run: every value-taking long option works with `--flag=value`.
        let opts = parse_cli_opts(
            iter(&[
                "m.gguf",
                "--prompt=hi",
                "--system=be brief",
                "--ctx=2048",
                "--max-tokens=7",
                "--temp=0.5",
                "--top-p=0.9",
                "--top-k=5",
                "--effort=low",
            ]),
            "run",
            DevMode::Off,
        )
        .expect("inline values parse")
        .expect("help was not requested");
        assert_eq!(opts.model, "m.gguf");
        assert_eq!(opts.prompt.as_deref(), Some("hi"));
        assert_eq!(opts.system.as_deref(), Some("be brief"));
        assert_eq!(opts.ctx, 2048);
        assert_eq!(opts.max_tokens, 7);
        assert!((opts.temperature - 0.5).abs() < 1e-6);
        assert!((opts.top_p - 0.9).abs() < 1e-6);
        assert_eq!(opts.top_k, 5);
        assert_eq!(opts.effort, "low");

        // A positional model path that contains `=` is not split.
        let opts = parse_cli_opts(iter(&["m=1.gguf", "-p", "hi"]), "run", DevMode::Off)
            .expect("positional with =")
            .expect("help was not requested");
        assert_eq!(opts.model, "m=1.gguf");

        // The attached value goes through the same range checks.
        let err = parse_cli_opts(iter(&["m.gguf", "-p", "hi", "--temp=-1"]), "run", DevMode::Off)
            .expect_err("negative temp");
        assert_eq!(err.exit_code(), 2);
        assert_eq!(err.to_string(), "invalid temp: -1 (must be finite and >= 0.0)");
        let err = parse_cli_opts(iter(&["m.gguf", "-p", "hi", "--ctx=1"]), "run", DevMode::Off)
            .expect_err("ctx below the minimum");
        assert_eq!(err.exit_code(), 2);

        // A switch never takes a value, and an empty value is still validated.
        let err = parse_cli_opts(iter(&["m.gguf", "-p", "hi", "--raw=1"]), "run", DevMode::Off)
            .expect_err("--raw takes no value");
        assert_eq!(err.to_string(), "option --raw does not take a value");
        let err = parse_cli_opts(iter(&["m.gguf", "-p", "hi", "--ctx="]), "run", DevMode::Off)
            .expect_err("empty ctx");
        assert_eq!(err.to_string(), "invalid ctx: ");

        // serve: only the error paths are exercised, since a valid parse binds.
        let err = parse_serve_and_run(iter(&["m.gguf", "--port=65536"]), DevMode::Off)
            .expect_err("port overflow");
        assert_eq!(err.to_string(), "invalid port: 65536");
        let err = parse_serve_and_run(iter(&["m.gguf", "--ctx=1"]), DevMode::Off)
            .expect_err("ctx below the minimum");
        assert_eq!(err.exit_code(), 2);

        // update: `--version=<tag>` reaches the tag validator, not curl.
        let err = crate::update::run_update(iter(&["--version=../bad"]))
            .expect_err("a path-like tag must be rejected");
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains("unsafe release tag"), "got: {err}");
        let err = crate::update::run_update(iter(&["--check=1"]))
            .expect_err("--check takes no value");
        assert_eq!(err.to_string(), "option --check does not take a value");
        let err = crate::update::run_update(iter(&["--help=1"]))
            .expect_err("--help takes no value");
        assert_eq!(err.to_string(), "option --help does not take a value");
    }

    #[test]
    fn models_command_help_exits_cleanly() {
        assert_eq!(
            parse_models_args(iter(&[])).expect("bare models lists the catalog"),
            ModelsRequest::Catalog
        );
        for flag in ["-h", "--help"] {
            assert_eq!(
                parse_models_args(iter(&[flag])).expect("help is not an error"),
                ModelsRequest::Help,
                "{flag}"
            );
        }
        for extra in [vec!["nope"], vec!["--help", "nope"]] {
            let err = parse_models_args(iter(&extra)).expect_err("unexpected argument");
            assert_eq!(err.exit_code(), 2, "got: {err}");
        }
        for needle in ["INKWELL_MODELS_DIR", "~/models", "-h, --help"] {
            assert!(
                MODELS_HELP.contains(needle),
                "models help must document {needle:?}"
            );
        }
    }

    #[test]
    fn unknown_first_argument_names_a_missing_path_or_suggests_a_command() {
        // A path-shaped argument is a model path, not a misspelled command.
        for path in [
            "~/models/m.gguf",
            "models/foo.gguf",
            "weights.safetensors",
            "/tmp/x.safetensors.index.json",
        ] {
            let err = unknown_command(path);
            assert_eq!(err.exit_code(), 2, "{path}");
            assert_eq!(err.to_string(), format!("model path not found: {path}"));
        }

        // Transposed or truncated subcommands get a spelling hint.
        for (typo, cmd) in [
            ("serv", "serve"),
            ("caht", "chat"),
            ("rnu", "run"),
            ("modles", "models"),
            ("updat", "update"),
        ] {
            let err = unknown_command(typo);
            assert_eq!(err.exit_code(), 2, "{typo}");
            assert_eq!(
                err.to_string(),
                format!("unknown command '{typo}'; did you mean '{cmd}'?")
            );
        }

        // Something unrelated gets no misleading suggestion.
        assert_eq!(
            unknown_command("frobnicate").to_string(),
            "unknown command 'frobnicate'"
        );
    }

    #[test]
    fn host_option_rejects_empty_and_spaced_addresses() {
        assert_eq!(parse_host("0.0.0.0").expect("plain ipv4"), "0.0.0.0");
        assert_eq!(parse_host("[::1]").expect("ipv6"), "[::1]");
        for bad in ["", " ", "127.0.0.1 8080", "local host", "\t"] {
            let err = parse_host(bad).expect_err("bad host must be rejected");
            assert_eq!(err.exit_code(), 2, "{bad:?}");
            assert!(err.to_string().starts_with("invalid host:"), "got: {err}");
        }
        // The real serve parser refuses before a socket is created.
        for argv in [vec!["m.gguf", "--host="], vec!["m.gguf", "--host", "127.0.0.1 8080"]] {
            let err = parse_serve_and_run(iter(&argv), DevMode::Off).expect_err("bad host");
            assert_eq!(err.exit_code(), 2, "{argv:?}");
        }
    }

    #[test]
    fn config_sections_and_quoted_values_are_read_correctly() {
        // A key inside a section configures that command, not the CLI.
        assert!(!dev_enabled_from(None, None, "[serve]\ndev = true\n"));
        assert!(!dev_enabled_from(None, None, "[serve]\ndev = true\n[run]\nverbose = true\n"));
        assert!(!dev_enabled_from(None, None, "[serve]\nport = 8080\n"));

        // A top-level key before the first section still counts.
        assert!(dev_enabled_from(None, None, "dev = true\n[serve]\ndev = false\n"));
        assert!(dev_enabled_from(None, None, "verbose = true\n"));

        // `#` inside a quoted value is part of the value, not a comment.
        assert!(dev_enabled_from(None, None, "note = \"a # b\"\ndev = true\n"));
        assert!(dev_enabled_from(None, None, "dev = true  # on\n"));
        assert!(!dev_enabled_from(None, None, "dev = false  # on\n"));

        // Quoted booleans are booleans.
        assert!(dev_enabled_from(None, None, "dev = \"true\"\n"));
        assert!(!dev_enabled_from(None, None, "dev = 'false'\n"));

        // The environment still wins over every config form.
        assert!(!dev_enabled_from(Some("0"), None, "dev = true\n"));
        assert!(!dev_enabled_from(Some("0"), None, "dev = \"true\"\n[serve]\ndev = true\n"));
    }

    #[test]
    fn help_documents_env_config_and_exit_codes() {
        for needle in [
            "INKWELL_MODELS_DIR",
            "INKWELL_DEV",
            "INKWELL_VERBOSE",
            "$XDG_CONFIG_HOME/inkwell/config.toml",
            "EXIT CODES:",
            "0  Success",
            "1  Runtime error",
            "2  Usage error",
        ] {
            assert!(HELP_TEXT.contains(needle), "help must document {needle:?}");
        }
    }

    #[test]
    fn version_rejects_extra_arguments_like_models_does() {
        assert!(
            print_version(&mut iter(&[])).is_ok(),
            "'inkwell --version' with no argument prints and succeeds"
        );
        let err = print_version(&mut iter(&["extra"])).expect_err("extra argument");
        assert_eq!(err.exit_code(), 2);
        assert_eq!(
            err.to_string(),
            "unexpected argument for 'inkwell --version': extra"
        );
    }

    #[test]
    fn bare_verbose_is_a_usage_error_with_a_hint() {
        // `inkwell -v` alone has nothing to be verbose about; it must not fall
        // through to "unknown command '-v'" or start the interactive menu.
        let err = bare_verbose_error();
        assert_eq!(err.exit_code(), 2);
        let msg = err.to_string();
        assert!(msg.contains("-v/--verbose is an option"), "got: {msg}");
        assert!(msg.contains("inkwell serve -v"), "got: {msg}");
    }
}
