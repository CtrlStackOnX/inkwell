//! Terminal UI/UX for `inkwell run` (one-shot) and `inkwell chat` (interactive REPL).

use crate::chat_template::{encode_chat_prompt, parse_effort, ChatMessage};
use crate::engine::{Engine, GenChunk, GenParams, GenStats};
use std::io::{self, BufRead, IsTerminal, Write};
use std::sync::atomic::AtomicBool;

/// Shared ANSI SGR styling so `main`, `cli_ui`, and `models` agree on colors.
pub mod ansi {
    /// Reset all attributes.
    pub const RESET: &str = "\x1b[0m";
    /// Bold.
    pub const BOLD: &str = "\x1b[1m";
    /// Faint / dim.
    pub const DIM: &str = "\x1b[2m";
    /// Italic.
    pub const ITALIC: &str = "\x1b[3m";
    /// Cyan foreground.
    pub const CYAN: &str = "\x1b[36m";
    /// Green foreground.
    pub const GREEN: &str = "\x1b[32m";
    /// Yellow foreground.
    pub const YELLOW: &str = "\x1b[33m";

    /// The escape code when writing to a terminal, otherwise nothing.
    #[must_use]
    pub fn color(tty: bool, code: &'static str) -> &'static str {
        if tty { code } else { "" }
    }
}

use ansi::{color, BOLD, CYAN, DIM, GREEN, ITALIC, RESET, YELLOW};

/// Options shared by `inkwell run` and `inkwell chat`.
#[derive(Debug, Clone)]
pub struct CliRunOpts {
    /// Model directory or `.gguf` file.
    pub model: String,
    /// Maximum context window.
    pub ctx: usize,
    /// Maximum tokens to generate per turn.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Nucleus sampling threshold.
    pub top_p: f32,
    /// Top-k cap.
    pub top_k: usize,
    /// Optional system prompt.
    pub system: Option<String>,
    /// Reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
    pub effort: String,
    /// One-shot prompt text (`inkwell run`).
    pub prompt: Option<String>,
    /// Skip chat template wrapping (`inkwell run --raw`).
    pub raw: bool,
}

impl Default for CliRunOpts {
    fn default() -> Self {
        Self {
            model: String::new(),
            ctx: 4096,
            max_tokens: 2048,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 40,
            system: None,
            effort: "none".to_owned(),
            prompt: None,
            raw: false,
        }
    }
}

#[cfg(unix)]
fn flush_stdin_tty() {
    if io::stdin().is_terminal() {
        unsafe {
            let _ = libc::tcflush(0, libc::TCIFLUSH);
        }
    }
}

#[cfg(not(unix))]
fn flush_stdin_tty() {}

#[cfg(unix)]
struct RawTtyGuard {
    orig: libc::termios,
}

#[cfg(unix)]
impl RawTtyGuard {
    fn enter() -> Option<Self> {
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(0, &mut orig) } != 0 {
            return None;
        }
        let mut raw = orig;
        raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;
        if unsafe { libc::tcsetattr(0, libc::TCSANOW, &raw) } != 0 {
            return None;
        }
        let _ = io::stdout().write_all(b"\x1b[?2004h");
        let _ = io::stdout().flush();
        Some(Self { orig })
    }
}

#[cfg(unix)]
impl Drop for RawTtyGuard {
    fn drop(&mut self) {
        let _ = io::stdout().write_all(b"\x1b[?2004l");
        let _ = io::stdout().flush();
        unsafe {
            let _ = libc::tcsetattr(0, libc::TCSANOW, &self.orig);
        }
    }
}

#[cfg(unix)]
fn stdin_has_more(timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd {
        fd: 0,
        events: libc::POLLIN,
        revents: 0,
    };
    unsafe { libc::poll(&mut pfd, 1, timeout_ms) > 0 && (pfd.revents & libc::POLLIN) != 0 }
}

#[cfg(unix)]
fn read_fd0_byte() -> Result<Option<u8>, String> {
    let mut b = 0u8;
    loop {
        let n = unsafe { libc::read(0, (&mut b as *mut u8).cast(), 1) };
        if n == 1 {
            return Ok(Some(b));
        }
        if n == 0 {
            return Ok(None);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(format!("stdin read error: {err}"));
    }
}

/// Read one user turn from stdin.
/// On a Unix TTY, reads unbuffered from fd 0 with bracketed paste (`\x1b[?2004h`)
/// so `Ctrl+Shift+V` (single or multi-line) and `Ctrl+C` behave cleanly without premature sends.
fn read_chat_turn(tty_out: bool) -> Result<Option<String>, String> {
    if !io::stdin().is_terminal() {
        let mut line = String::new();
        let n = io::stdin()
            .lock()
            .read_line(&mut line)
            .map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        return Ok(Some(line));
    }

    #[cfg(unix)]
    {
        flush_stdin_tty();
        let _guard = RawTtyGuard::enter();
        let mut out = io::stdout();
        let mut buf: Vec<u8> = Vec::new();
        let mut in_paste = false;
        let mut paste_buf: Vec<u8> = Vec::new();
        let mut paste_lines = 0usize;

        loop {
            let Some(byte) = read_fd0_byte()? else {
                return Ok(None);
            };

            // Escape sequence handling (bracketed paste start/end, arrow keys)
            if byte == 0x1b {
                let mut seq = vec![0x1b];
                if stdin_has_more(30) {
                    if let Some(next) = read_fd0_byte()? {
                        seq.push(next);
                        if next == b'[' {
                            while seq.len() < 12 && stdin_has_more(20) {
                                if let Some(ch) = read_fd0_byte()? {
                                    seq.push(ch);
                                    if (0x40..=0x7e).contains(&ch) {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
                if seq == b"\x1b[200~" {
                    in_paste = true;
                    paste_buf.clear();
                    paste_lines = 0;
                    continue;
                }
                if seq == b"\x1b[201~" {
                    in_paste = false;
                    buf.extend_from_slice(&paste_buf);
                    if paste_lines == 0 {
                        let _ = out.write_all(&paste_buf);
                    } else {
                        let _ = write!(
                            out,
                            "{}[pasted {} lines — press Enter to send]{} ",
                            color(tty_out, DIM),
                            paste_lines + 1,
                            color(tty_out, RESET)
                        );
                    }
                    paste_buf.clear();
                    let _ = out.flush();
                    continue;
                }
                continue;
            }

            if !in_paste {
                match byte {
                    // Ctrl+C: clear current input if non-empty, else exit chat cleanly (into 4s warm handoff)
                    3 => {
                        if buf.is_empty() {
                            let _ = writeln!(out, "^C");
                            let _ = out.flush();
                            return Ok(None);
                        }
                        buf.clear();
                        let _ = write!(
                            out,
                            "^C\n{}{}you ›{} ",
                            color(tty_out, BOLD),
                            color(tty_out, GREEN),
                            color(tty_out, RESET)
                        );
                        let _ = out.flush();
                    }
                    // Ctrl+D on empty line -> EOF
                    4 if buf.is_empty() => {
                        let _ = writeln!(out);
                        return Ok(None);
                    }
                    // Enter
                    b'\r' | b'\n' => {
                        // Fallback for terminals without bracketed paste: if more bytes
                        // arrive immediately (<20ms), treat as multi-line paste continuation.
                        if stdin_has_more(20) {
                            buf.push(b'\n');
                            let _ = writeln!(out);
                            let _ = out.flush();
                            continue;
                        }
                        let _ = writeln!(out);
                        let _ = out.flush();
                        return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
                    }
                    // Backspace / DEL
                    0x7f | 0x08 => {
                        if let Some(last) = buf.pop() {
                            if (last & 0xC0) == 0x80 {
                                while let Some(&prev) = buf.last() {
                                    buf.pop();
                                    if (prev & 0xC0) != 0x80 {
                                        break;
                                    }
                                }
                            }
                            let _ = write!(out, "\x08 \x08");
                            let _ = out.flush();
                        }
                    }
                    // Ctrl+U: clear current input
                    21 => {
                        buf.clear();
                        let _ = write!(
                            out,
                            "\r\x1b[2K{}{}you ›{} ",
                            color(tty_out, BOLD),
                            color(tty_out, GREEN),
                            color(tty_out, RESET)
                        );
                        let _ = out.flush();
                    }
                    other => {
                        buf.push(other);
                        let _ = out.write_all(&[other]);
                        let _ = out.flush();
                    }
                }
            } else {
                // Inside bracketed paste: normalize CR/CRLF -> LF
                if byte == b'\r' {
                    paste_buf.push(b'\n');
                    paste_lines += 1;
                } else if byte == b'\n' {
                    if paste_buf.last() != Some(&b'\n') {
                        paste_buf.push(b'\n');
                        paste_lines += 1;
                    }
                } else {
                    paste_buf.push(byte);
                }
            }
        }
    }

    #[cfg(not(unix))]
    {
        let mut line = String::new();
        let n = io::stdin()
            .lock()
            .read_line(&mut line)
            .map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(line))
    }
}

/// Load the model behind the shared `inkwell loading …` banner.
///
/// The banner goes to stderr, so it is styled by stderr's tty-ness even when
/// stdout is redirected to a file.
fn load_engine(opts: &CliRunOpts) -> Result<Engine, String> {
    let tty_err = io::stderr().is_terminal();
    eprintln!(
        "{}inkwell{} loading {} (ctx={})...",
        color(tty_err, BOLD),
        color(tty_err, RESET),
        opts.model,
        opts.ctx
    );
    Engine::load(&opts.model, opts.ctx)
}

/// Streams generation chunks to stdout, owning the `[thinking]` → answer
/// transition so `run` and `chat` render identical output.
struct StreamPrinter {
    /// Style escapes are only emitted on a terminal.
    tty: bool,
    /// Newline written before the `[thinking]` banner (chat prints on the same
    /// line as its prompt, so it needs one).
    thinking_lead: &'static str,
    /// One-time prefix (e.g. the chat `inkwell ›` prompt marker).
    prefix_printed: bool,
    in_thinking: bool,
}

impl StreamPrinter {
    /// Printer bound to stdout, styling only when stdout is a terminal.
    fn stdout(thinking_lead: &'static str) -> Self {
        Self {
            tty: io::stdout().is_terminal(),
            thinking_lead,
            prefix_printed: false,
            in_thinking: false,
        }
    }

    /// Emit `prefix` before the first streamed byte; later calls do nothing.
    fn begin<W: Write>(&mut self, out: &mut W, prefix: &str) {
        if self.prefix_printed {
            return;
        }
        self.prefix_printed = true;
        let _ = write!(out, "{prefix}");
    }

    fn chunk<W: Write>(&mut self, out: &mut W, chunk: &GenChunk) {
        match chunk {
            GenChunk::Reasoning(s) => {
                if !self.in_thinking {
                    let _ = write!(
                        out,
                        "{}{}{}[thinking] ",
                        self.thinking_lead,
                        color(self.tty, DIM),
                        color(self.tty, ITALIC)
                    );
                    self.in_thinking = true;
                }
                let _ = write!(out, "{s}");
            }
            GenChunk::Content(s) => {
                if self.in_thinking {
                    let _ = write!(out, "{}\n\n", color(self.tty, RESET));
                    self.in_thinking = false;
                }
                let _ = write!(out, "{s}");
            }
            GenChunk::ToolCall(_) => {}
        }
        let _ = out.flush();
    }

    /// Close a `[thinking]` block left open by the last chunk.
    fn finish<W: Write>(&mut self, out: &mut W) {
        if self.in_thinking {
            let _ = write!(out, "{}", color(self.tty, RESET));
            self.in_thinking = false;
        }
    }
}

/// Shared `prefill … · decode … · finish=…` throughput line.
fn format_stats(stats: &GenStats) -> String {
    let trunc = if stats.finish_reason == "length" {
        " · truncated (max_tokens)"
    } else {
        ""
    };
    format!(
        "prefill {} tok ({:.1} tok/s) · decode {} tok ({:.1} tok/s) · finish={}{trunc}",
        stats.prefilled_tokens,
        stats.prefill_tps(),
        stats.completion_tokens,
        stats.decode_tps(),
        stats.finish_reason
    )
}

/// Commands shared by both the banner and `/help`.
const COMMAND_HELP: &str =
    "/clear  /effort <none|minimal|low|medium|high|xhigh|max>  /temp <f32>  /system <text>  /exit";

/// One slash command from the interactive REPL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatCommand<'a> {
    /// `/exit`, `/quit`, `/q`
    Quit,
    /// `/clear`, `/reset`
    Clear,
    /// `/effort <level>` (validated by [`parse_effort`] at the call site)
    Effort(&'a str),
    /// `/temp <f32>` (validated at the call site)
    Temp(&'a str),
    /// `/system <text>`
    System(&'a str),
    /// `/help`
    Help,
    /// Unknown command name, without the leading slash.
    Unknown(&'a str),
}

/// Parse one REPL line into a [`ChatCommand`], or `None` when the line is a
/// chat message rather than a slash command.
fn parse_command(input: &str) -> Option<ChatCommand<'_>> {
    let cmd = input.strip_prefix('/')?;
    let (name, arg) = cmd.split_once(' ').map_or((cmd, ""), |(n, a)| (n, a.trim()));
    Some(match name {
        "exit" | "quit" | "q" => ChatCommand::Quit,
        "clear" | "reset" => ChatCommand::Clear,
        "effort" => ChatCommand::Effort(arg),
        "temp" => ChatCommand::Temp(arg),
        "system" => ChatCommand::System(arg),
        "help" => ChatCommand::Help,
        other => ChatCommand::Unknown(other),
    })
}

/// One-shot prompt execution with live token streaming.
pub fn run_oneshot(opts: &CliRunOpts) -> Result<(), String> {
    let effort = parse_effort(Some(&opts.effort))?;
    let prompt = opts
        .prompt
        .as_deref()
        .ok_or_else(|| "missing prompt: pass -p \"<prompt>\"".to_owned())?;
    let tty_err = io::stderr().is_terminal();

    let mut engine = load_engine(opts)?;

    let ids = if opts.raw {
        engine.tokenizer().encode(prompt)
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = &opts.system {
            msgs.push(ChatMessage {
                role: "system".to_owned(),
                content: sys.clone(),
                ..ChatMessage::default()
            });
        }
        msgs.push(ChatMessage {
            role: "user".to_owned(),
            content: prompt.to_owned(),
            ..ChatMessage::default()
        });
        encode_chat_prompt(engine.tokenizer(), &msgs, effort)?
    };

    let params = GenParams {
        max_tokens: opts.max_tokens,
        temperature: opts.temperature,
        top_p: opts.top_p,
        top_k: opts.top_k,
        chat_mode: !opts.raw,
        ..GenParams::default()
    };

    let cancel = AtomicBool::new(false);
    let mut out = io::stdout().lock();
    let mut printer = StreamPrinter::stdout("");
    let stats = engine.generate(&ids, &params, &cancel, |chunk| {
        printer.chunk(&mut out, &chunk);
        true
    })?;
    printer.finish(&mut out);
    let _ = writeln!(out);
    eprintln!(
        "{}{}{}",
        color(tty_err, DIM),
        format_stats(&stats),
        color(tty_err, RESET)
    );
    Ok(())
}

/// Interactive multi-turn terminal chat REPL (loads model, then runs [`run_chat_with_engine`]).
pub fn run_chat(opts: &CliRunOpts) -> Result<Engine, String> {
    let mut engine = load_engine(opts)?;
    run_chat_with_engine(&mut engine, opts)?;
    Ok(engine)
}

/// Interactive multi-turn terminal chat REPL using an already-loaded [`Engine`].
pub fn run_chat_with_engine(engine: &mut Engine, opts: &CliRunOpts) -> Result<(), String> {
    let mut effort = parse_effort(Some(&opts.effort))?;
    let mut effort_label = opts.effort.clone();
    let mut temperature = opts.temperature;
    let tty = io::stdout().is_terminal();

    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = &opts.system {
        history.push(ChatMessage {
            role: "system".to_owned(),
            content: sys.clone(),
            ..ChatMessage::default()
        });
    }

    println!(
        "\n{}{}inkwell chat{}  {}model={} · ctx={} · effort={} · temp={:.2}{}",
        color(tty, BOLD),
        color(tty, CYAN),
        color(tty, RESET),
        color(tty, DIM),
        engine.model_id(),
        engine.max_ctx(),
        effort_label,
        temperature,
        color(tty, RESET)
    );
    println!(
        "{}commands: {}{}\n",
        color(tty, DIM),
        COMMAND_HELP,
        color(tty, RESET)
    );

    loop {
        print!("{}{}you ›{} ", color(tty, BOLD), color(tty, GREEN), color(tty, RESET));
        let _ = io::stdout().flush();
        let Some(line) = read_chat_turn(tty)? else {
            println!();
            break;
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if let Some(cmd) = parse_command(input) {
            match cmd {
                ChatCommand::Quit => break,
                ChatCommand::Clear => {
                    history.retain(|m| m.role == "system");
                    println!("{}history cleared.{}\n", color(tty, DIM), color(tty, RESET));
                }
                ChatCommand::Effort(arg) => match parse_effort(Some(arg)) {
                    Ok(v) => {
                        effort = v;
                        arg.clone_into(&mut effort_label);
                        println!(
                            "{}effort set to {effort_label} ({effort}).{}\n",
                            color(tty, DIM),
                            color(tty, RESET)
                        );
                    }
                    Err(e) => println!("{}{e}{}\n", color(tty, YELLOW), color(tty, RESET)),
                },
                ChatCommand::Temp(arg) => match arg.parse::<f32>() {
                    // Finite range check: NaN and infinities fail `contains`.
                    Ok(v) if (0.0..=2.0).contains(&v) => {
                        temperature = v;
                        println!(
                            "{}temperature set to {temperature:.2}.{}\n",
                            color(tty, DIM),
                            color(tty, RESET)
                        );
                    }
                    _ => println!(
                        "{}usage: /temp <float in 0.0..=2.0>{}\n",
                        color(tty, YELLOW),
                        color(tty, RESET)
                    ),
                },
                ChatCommand::System(arg) => {
                    history.retain(|m| m.role != "system");
                    if !arg.is_empty() {
                        history.insert(
                            0,
                            ChatMessage {
                                role: "system".to_owned(),
                                content: arg.to_owned(),
                                ..ChatMessage::default()
                            },
                        );
                    }
                    println!("{}system prompt updated.{}\n", color(tty, DIM), color(tty, RESET));
                }
                ChatCommand::Help => {
                    println!("{}{COMMAND_HELP}{}\n", color(tty, DIM), color(tty, RESET));
                }
                ChatCommand::Unknown(name) => println!(
                    "{}unknown command: /{name} (try /help){}\n",
                    color(tty, YELLOW),
                    color(tty, RESET)
                ),
            }
            continue;
        }

        history.push(ChatMessage {
            role: "user".to_owned(),
            content: input.to_owned(),
            ..ChatMessage::default()
        });

        let ids = encode_chat_prompt(engine.tokenizer(), &history, effort)?;
        let params = GenParams {
            max_tokens: opts.max_tokens,
            temperature,
            top_p: opts.top_p,
            top_k: opts.top_k,
            chat_mode: true,
            ..GenParams::default()
        };
        let prompt = format!(
            "{}{}inkwell ›{} ",
            color(tty, BOLD),
            color(tty, CYAN),
            color(tty, RESET)
        );

        let cancel = AtomicBool::new(false);
        let mut reply = String::new();
        let mut reasoning = String::new();
        let mut printer = StreamPrinter::stdout("\n");
        let mut out = io::stdout().lock();

        match engine.generate(&ids, &params, &cancel, |chunk| {
            printer.begin(&mut out, &prompt);
            match &chunk {
                GenChunk::Reasoning(s) => reasoning.push_str(s),
                GenChunk::Content(s) => reply.push_str(s),
                GenChunk::ToolCall(_) => {}
            }
            printer.chunk(&mut out, &chunk);
            true
        }) {
            Ok(stats) => {
                printer.finish(&mut out);
                let _ = writeln!(out);
                drop(out);
                println!(
                    "{}{}{}\n",
                    color(tty, DIM),
                    format_stats(&stats),
                    color(tty, RESET)
                );
                history.push(ChatMessage {
                    role: "assistant".to_owned(),
                    content: reply,
                    reasoning_content: if reasoning.is_empty() {
                        None
                    } else {
                        Some(reasoning)
                    },
                    ..ChatMessage::default()
                });
            }
            Err(e) => {
                drop(out);
                history.pop();
                // A full context window is recoverable interactively.
                let hint = if e.contains("exceeds max_ctx") {
                    " (try /clear)"
                } else {
                    ""
                };
                println!(
                    "\n{}error: {e}{hint}{}\n",
                    color(tty, YELLOW),
                    color(tty, RESET)
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{parse_command, ChatCommand};

    #[test]
    fn parse_command_recognizes_clear_and_reset() {
        assert_eq!(parse_command("/clear"), Some(ChatCommand::Clear));
        assert_eq!(parse_command("/reset"), Some(ChatCommand::Clear));
    }

    #[test]
    fn parse_command_keeps_the_effort_argument_verbatim() {
        assert_eq!(
            parse_command("/effort xhigh"),
            Some(ChatCommand::Effort("xhigh"))
        );
        // The level itself is validated by `parse_effort` at the call site.
        assert_eq!(
            parse_command("/effort bogus"),
            Some(ChatCommand::Effort("bogus"))
        );
        assert_eq!(parse_command("/effort"), Some(ChatCommand::Effort("")));
    }

    #[test]
    fn parse_command_passes_temperature_text_through_for_validation() {
        // `nan` parses as f32 but must be rejected by the REPL's range check.
        assert_eq!(parse_command("/temp nan"), Some(ChatCommand::Temp("nan")));
        assert_eq!(parse_command("/temp 3.0"), Some(ChatCommand::Temp("3.0")));
    }

    #[test]
    fn parse_command_keeps_spaces_in_the_system_prompt() {
        assert_eq!(
            parse_command("/system be terse and exact"),
            Some(ChatCommand::System("be terse and exact"))
        );
        assert_eq!(parse_command("/system   padded  "), Some(ChatCommand::System("padded")));
    }

    #[test]
    fn parse_command_reports_unknown_commands_and_ignores_plain_messages() {
        assert_eq!(parse_command("/nope"), Some(ChatCommand::Unknown("nope")));
        assert_eq!(parse_command("/"), Some(ChatCommand::Unknown("")));
        assert_eq!(parse_command("hello /clear"), None);
        assert_eq!(parse_command(""), None);
    }
}
