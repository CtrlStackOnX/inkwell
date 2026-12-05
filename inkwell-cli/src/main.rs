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
  inkwell update [--check|--rollback]   Update inkwell from GitHub Releases (SHA-256 verified)\n\
  inkwell <model> --run                 Legacy benchmark harness\n\
\n\
GLOBAL OPTIONS:\n\
  -h, --help              Show this help and exit\n\
  -V, --version           Show the version and exit\n\
  --dev                   Developer diagnostics (same as INKWELL_DEV=1)\n\
\n\
SERVE OPTIONS:\n\
  --host <addr>           Bind address (default: 127.0.0.1)\n\
  --port <port>           Bind port (default: 8080; 0 picks an ephemeral port)\n\
  --ctx <tokens>          Max context length, minimum 256 (default: 4096)\n\
  --effort <level>        Default reasoning effort: none|minimal|low|medium|high|xhigh|max (default: none)\n\
\n\
CHAT / RUN OPTIONS:\n\
  -p, --prompt <text>     Prompt text (required for `run`, rejected by `chat`)\n\
  --system <text>         System prompt\n\
  --ctx <tokens>          Max context length, minimum 256 (default: 4096)\n\
  --max-tokens <n>        Max generated tokens (default: 2048)\n\
  --temp <f32>            Sampling temperature, 0.0 = greedy (default: 0.0)\n\
  --top-p <f32>           Nucleus sampling threshold (default: 0.95)\n\
  --top-k <n>             Top-k sampling cap (default: 40)\n\
  --effort <level>        Reasoning effort: none|minimal|low|medium|high|xhigh|max (default: none)\n\
  --raw                   Skip chat template (`run` only, rejected by `chat`)\n\
"
);

/// Smallest accepted context window (one short chat prompt + its reply).
const MIN_CTX: usize = 256;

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
    "--model",
];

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
fn parse_ctx(v: &str) -> Result<usize, String> {
    let ctx: usize = v.parse().map_err(|_| format!("invalid ctx: {v}"))?;
    if ctx < MIN_CTX {
        return Err(format!("invalid ctx: {v} (minimum {MIN_CTX})"));
    }
    Ok(ctx)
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

fn next_val(args: &mut std::vec::IntoIter<String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

/// Profile-level developer diagnostics setting: reads `dev = true` from
/// `$XDG_CONFIG_HOME/inkwell/config.toml` (or `~/.config/inkwell/config.toml`),
/// with `INKWELL_DEV=1` / `INKWELL_VERBOSE=1` as env overrides.
fn env_dev_enabled() -> bool {
    if std::env::var_os("INKWELL_DEV").is_some() || std::env::var_os("INKWELL_VERBOSE").is_some() {
        return true;
    }
    let cfg_path = std::env::var("XDG_CONFIG_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|d| std::path::PathBuf::from(d).join("inkwell/config.toml"))
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| std::path::PathBuf::from(h).join(".config/inkwell/config.toml"))
        });
    let Some(path) = cfg_path else { return false };
    let Ok(contents) = std::fs::read_to_string(path) else { return false };
    for raw in contents.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if (key == "dev" || key == "verbose") && val.eq_ignore_ascii_case("true") {
                return true;
            }
        }
    }
    false
}

/// Run the interactive `inkwell` menu on the large-stack worker thread so a loaded
/// `Engine` can stay resident across `chat <-> serve` switches and quietly unload
/// after 4 seconds of idle time at the menu.
fn interactive_launcher(dev_mode: bool) -> Result<(), String> {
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
            let ready = unsafe { libc::poll(&mut pfd, 1, timeout) };
            if ready > 0 {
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
            if ready < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    return Ok(None);
                }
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

fn interactive_launcher_inner(dev_mode: bool) -> Result<(), String> {
    use std::io::{self, IsTerminal, Write};
    use std::time::Duration;

    let tty = io::stdout().is_terminal();
    let (b, c, d, r) = (
        cli_ui::ansi::color(tty, cli_ui::ansi::BOLD),
        cli_ui::ansi::color(tty, cli_ui::ansi::CYAN),
        cli_ui::ansi::color(tty, cli_ui::ansi::DIM),
        cli_ui::ansi::color(tty, cli_ui::ansi::RESET),
    );

    let mut warm: Option<(String, engine::Engine)> = None;

    loop {
        println!("\n{b}{c}inkwell {}{r}  {d}EXL3 inference engine{r}\n", env!("CARGO_PKG_VERSION"));
        println!("  {c}[1]{r} {b}serve{r}    {d}OpenAI-compatible HTTP/SSE server (http://127.0.0.1:8080/v1){r}");
        println!("  {c}[2]{r} {b}chat{r}     {d}Interactive multi-turn terminal chat{r}");
        println!("  {c}[3]{r} {b}models{r}   {d}List local EXL3 models & Hugging Face presets{r}");
        println!("  {d}[q] quit{r}\n");

        print!("{b}Choose an action [1-3] (default 1, q=quit):{r} ");
        let _ = io::stdout().flush();

        let Some(line) = read_menu_line_with_idle_unload(&mut warm, Duration::from_secs(4))? else {
            return Ok(());
        };

        match line.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "serve" => {
                inkwell_run::runner::set_verbose(dev_mode || env_dev_enabled());
                let (model_path, mut eng) = if let Some((path, eng)) = warm.take() {
                    (path, eng)
                } else {
                    let chosen = models::select_or_download_model()?;
                    if chosen.vision_enabled {
                        eprintln!("inkwell: vision tower = ON (soft flag; text-only inference active in v0.1)");
                    }
                    eprintln!("inkwell serve: loading {} (ctx=4096)...", chosen.path);
                    let eng = engine::Engine::load(&chosen.path, 4096)?;
                    (chosen.path, eng)
                };
                let serve_opts = server::ServeOpts {
                    model: model_path.clone(),
                    host: "127.0.0.1".to_owned(),
                    port: 8080,
                    ctx: 4096,
                    default_effort: "none".to_owned(),
                };
                server::run_server_with_engine(&mut eng, &serve_opts)?;
                warm = Some((model_path, eng));
            }
            "2" | "chat" => {
                inkwell_run::runner::set_verbose(dev_mode || env_dev_enabled());
                let (model_path, mut eng) = if let Some((path, eng)) = warm.take() {
                    (path, eng)
                } else {
                    let chosen = models::select_or_download_model()?;
                    if chosen.vision_enabled {
                        eprintln!("inkwell: vision tower = ON (soft flag; text-only inference active in v0.1)");
                    }
                    eprintln!("inkwell loading {} (ctx=4096)...", chosen.path);
                    let eng = engine::Engine::load(&chosen.path, 4096)?;
                    (chosen.path, eng)
                };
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

fn parse_serve_and_run(
    mut args: std::vec::IntoIter<String>,
    dev_flag: bool,
) -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut verbose = dev_flag || env_dev_enabled();
    let mut opts = server::ServeOpts {
        model: String::new(),
        host: "127.0.0.1".to_owned(),
        port: 8080,
        ctx: 4096,
        default_effort: "none".to_owned(),
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => opts.host = next_val(&mut args, "--host")?,
            "--port" => {
                let v = next_val(&mut args, "--port")?;
                opts.port = v.parse().map_err(|_| format!("invalid port: {v}"))?;
            }
            "--ctx" => {
                let v = next_val(&mut args, "--ctx")?;
                opts.ctx = parse_ctx(&v)?;
            }
            "--effort" => {
                let v = next_val(&mut args, "--effort")?;
                chat_template::parse_effort(Some(&v))?;
                opts.default_effort = v;
            }
            "--dev" | "-v" | "--verbose" => verbose = true,
            "-h" | "--help" => {
                print!("{HELP_TEXT}");
                return Ok(());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option for serve: {other}"));
            }
            other if model.is_none() => model = Some(other.to_owned()),
            other => return Err(format!("unexpected extra positional argument: {other}")),
        }
    }
    inkwell_run::runner::set_verbose(verbose);
    opts.model = match model {
        Some(m) => m,
        None => {
            let chosen = models::select_or_download_model()?;
            if chosen.vision_enabled {
                eprintln!("inkwell: vision tower = ON (soft flag; text-only inference active in v0.1)");
            }
            chosen.path
        }
    };
    run_on_big_stack(move || server::run_server(&opts).map(|_| ()))
}

fn parse_cli_opts(
    mut args: std::vec::IntoIter<String>,
    cmd: &str,
    dev_flag: bool,
) -> Result<cli_ui::CliRunOpts, String> {
    let mut model: Option<String> = None;
    let mut verbose = dev_flag || env_dev_enabled();
    let mut opts = cli_ui::CliRunOpts::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-p" | "--prompt" => {
                if cmd == "chat" {
                    return Err(format!(
                        "option {arg} is only valid for 'inkwell run', not 'inkwell chat'"
                    ));
                }
                opts.prompt = Some(next_val(&mut args, &arg)?);
            }
            "--system" => opts.system = Some(next_val(&mut args, "--system")?),
            "--ctx" => {
                let v = next_val(&mut args, "--ctx")?;
                opts.ctx = parse_ctx(&v)?;
            }
            "--max-tokens" => {
                let v = next_val(&mut args, "--max-tokens")?;
                opts.max_tokens = v.parse().map_err(|_| format!("invalid max-tokens: {v}"))?;
            }
            "--temp" | "--temperature" => {
                let v = next_val(&mut args, &arg)?;
                opts.temperature = v.parse().map_err(|_| format!("invalid temp: {v}"))?;
            }
            "--top-p" => {
                let v = next_val(&mut args, "--top-p")?;
                opts.top_p = v.parse().map_err(|_| format!("invalid top-p: {v}"))?;
            }
            "--top-k" => {
                let v = next_val(&mut args, "--top-k")?;
                opts.top_k = v.parse().map_err(|_| format!("invalid top-k: {v}"))?;
            }
            "--effort" => {
                let v = next_val(&mut args, "--effort")?;
                chat_template::parse_effort(Some(&v))?;
                opts.effort = v;
            }
            "--raw" => {
                if cmd == "chat" {
                    return Err(
                        "option --raw is only valid for 'inkwell run', not 'inkwell chat'"
                            .to_owned(),
                    );
                }
                opts.raw = true;
            }
            "--dev" | "-v" | "--verbose" => verbose = true,
            "-h" | "--help" => {
                print!("{HELP_TEXT}");
                std::process::exit(0);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option for {cmd}: {other}"));
            }
            other if model.is_none() => model = Some(other.to_owned()),
            other => return Err(format!("unexpected extra positional argument: {other}")),
        }
    }
    inkwell_run::runner::set_verbose(verbose);
    opts.model = match model {
        Some(m) => m,
        None => {
            let chosen = models::select_or_download_model()?;
            if chosen.vision_enabled {
                eprintln!("inkwell: vision tower = ON (soft flag; text-only inference active in v0.1)");
            }
            chosen.path
        }
    };
    Ok(opts)
}

fn main() {
    let (raw_args, dev_flag) = strip_dev_flag(std::env::args().skip(1).collect());
    let mut args = raw_args.into_iter();
    let Some(first) = args.next() else {
        if let Err(e) = interactive_launcher(dev_flag) {
            if e != "cancelled" {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        return;
    };
    match first.as_str() {
        "-h" | "--help" | "help" => {
            print!("{HELP_TEXT}");
            return;
        }
        "-V" | "--version" => {
            println!("inkwell {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        "models" => {
            if let Some(extra) = args.next() {
                eprintln!("error: unexpected argument for 'inkwell models': {extra}");
                eprintln!("Run 'inkwell --help' for usage.");
                std::process::exit(2);
            }
            models::print_model_catalog();
            return;
        }
        "update" => {
            if let Err(e) = update::run_update(args) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
            return;
        }
        "serve" => {
            if let Err(e) = parse_serve_and_run(args, dev_flag) {
                if e != "cancelled" {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
            return;
        }
        "chat" => {
            let res = parse_cli_opts(args, "chat", dev_flag)
                .and_then(|chat_opts| run_on_big_stack(move || cli_ui::run_chat(&chat_opts).map(|_| ())));
            if let Err(e) = res {
                if e != "cancelled" {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
            return;
        }
        "run" => {
            let res = parse_cli_opts(args, "run", dev_flag)
                .and_then(|opts| run_on_big_stack(move || cli_ui::run_oneshot(&opts)));
            if let Err(e) = res {
                // Quitting the model picker is not an error, same as chat/serve.
                if e != "cancelled" {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
            return;
        }
        _ => {}
    }

    let path = first;
    // Anything that is not a known subcommand must be a model path on disk.
    // A typo'd subcommand exits cleanly instead of panicking inside GgufFile::open.
    if !std::path::Path::new(&path).exists() {
        eprintln!("error: unknown command '{path}'");
        eprintln!("Run 'inkwell --help' for usage.");
        std::process::exit(2);
    }
    if let Err(e) = dev::run_legacy(path, args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_cli_opts, parse_ctx, strip_dev_flag, HELP_TEXT};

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
    fn ctx_below_minimum_is_rejected_at_parse_time() {
        assert!(parse_ctx("255").is_err());
        assert!(parse_ctx("nope").is_err());
        assert_eq!(parse_ctx("256").expect("minimum ctx"), 256);
        assert_eq!(parse_ctx("4096").expect("default ctx"), 4096);
    }

    #[test]
    fn chat_rejects_prompt_and_raw_options() {
        for flag in ["-p", "--prompt"] {
            let err = parse_cli_opts(iter(&["m.gguf", flag, "hi"]), "chat", false)
                .expect_err("chat must reject prompt flags");
            assert_eq!(
                err,
                format!("option {flag} is only valid for 'inkwell run', not 'inkwell chat'")
            );
        }
        let err = parse_cli_opts(iter(&["m.gguf", "--raw"]), "chat", false)
            .expect_err("chat must reject --raw");
        assert_eq!(
            err,
            "option --raw is only valid for 'inkwell run', not 'inkwell chat'"
        );
        let opts = parse_cli_opts(iter(&["m.gguf", "-p", "hi"]), "run", false).expect("run prompt");
        assert_eq!(opts.prompt.as_deref(), Some("hi"));
    }

    #[test]
    fn extra_positional_argument_is_not_reported_as_an_unknown_flag() {
        let err = parse_cli_opts(iter(&["m.gguf", "second.gguf"]), "run", false)
            .expect_err("extra positional");
        assert_eq!(err, "unexpected extra positional argument: second.gguf");

        let err = parse_cli_opts(iter(&["m.gguf", "--nope"]), "run", false)
            .expect_err("unknown flag");
        assert_eq!(err, "unknown option for run: --nope");
    }

    #[test]
    fn invalid_effort_is_rejected_before_model_load() {
        let err = parse_cli_opts(iter(&["m.gguf", "--effort", "bogus"]), "run", false)
            .expect_err("bad effort");
        assert!(err.contains("unknown reasoning_effort"), "got: {err}");
    }
}
