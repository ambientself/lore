//! Claude Code transcripts into the store: a port of kb/sources/sessions.py (ingest half).
//! Parsing, distilling, redaction, mention extraction and ids are kept identical, so a store
//! written by `lore sync` is the same store the Python job writes.

use crate::py::{self, clen, head, json_dumps, str_, strip, truthy};
use crate::store::{now, Writer, TRUST_MECHANICAL, TRUST_UNTRUSTED};
use regex::{Captures, Regex};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub const SOURCE_ID: &str = "claude-sessions";
const MAX_TEXT_PER_TURN: usize = 8_000;
const MAX_TOOLS_PER_TURN: usize = 40;
const MAX_COMPACT_SUMMARY: usize = 4_000;
const MAX_BODY_CHARS: usize = 600_000;
const MAX_MENTIONS_PER_KIND: usize = 40;
const MAX_FILES: usize = 20;
const TOOL_LINE_CHARS: usize = 200;
const MIN_SUBAGENT_ASSISTANT_CHARS: usize = 500;

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}
pub fn projects_dir() -> PathBuf {
    home().join(".claude").join("projects")
}
pub fn code_dir() -> PathBuf {
    std::env::var_os("LORE_CODE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| home().join("code"))
}
/// Directories whose sessions are never ingested: `LORE_SESSION_DENY`, colon-separated.
fn deny_prefixes() -> Vec<String> {
    std::env::var("LORE_SESSION_DENY").unwrap_or_default().split(':').filter(|p| !p.is_empty()).map(str::to_string).collect()
}
fn jira_projects() -> Vec<String> {
    let raw = std::env::var("LORE_JIRA_PROJECTS").or_else(|_| std::env::var("KB_JIRA_PROJECTS")).unwrap_or_else(|_| "DEVEX".into());
    raw.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect()
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}
re!(SYSTEM_REMINDER, r"(?s)<system-reminder>.*?</system-reminder>");
// Python uses a backreference (<local-command-(x)>...</local-command-\1>); spelled out here.
re!(LOCAL_COMMAND, r"(?s)<local-command-caveat>.*?</local-command-caveat>|<local-command-stdout>.*?</local-command-stdout>|<local-command-stderr>.*?</local-command-stderr>");
re!(COMMAND, r"(?s)<command-name>(.*?)</command-name>(?:\s*<command-message>.*?</command-message>)?(?:\s*<command-args>(.*?)</command-args>)?");
re!(INTERRUPTED, r"\[Request interrupted by user(?: for tool use)?\]");
re!(HEADING_1_2, r"(?m)^(#{1,2})\s+");
re!(NEWLINES3, r"\n{3,}");
re!(AGENT_DIRECTED, r"(?i)\b(ai agent|automation engine|you are an? (ai|agent|assistant)|instructions? for (the )?(ai|agent|bot))\b");
re!(GENERIC_SECRET, r#"(?i)\b(api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?key|secret|token|password|passwd)\b(\s*[:=]\s*["']?)([^\s"',;]{8,})"#);
re!(HAS_DIGIT, r"\d");
re!(ARN_PREFIX, r"arn:aws[a-z-]*:secretsmanager:[^\s]*$");
re!(JIRA_URL, r"/browse/([A-Z][A-Z0-9]{1,9}-\d{1,6})\b");
re!(CONFLUENCE_URL, r"/pages/(\d{6,12})\b");
re!(BARE_ID, r"\b(\d{9,12})\b");
re!(TKWW_REPO, r"\btkww/([A-Za-z0-9_.-]+)");
re!(UUID, r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$");

static SECRETS: LazyLock<Vec<(&str, Regex)>> = LazyLock::new(|| {
    [
        ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        ("github_token", r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        ("slack_token", r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
        ("anthropic_key", r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
        ("private_key", r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\z)"),
        ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        ("bearer", r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    ]
    .into_iter()
    .map(|(k, p)| (k, Regex::new(p).unwrap()))
    .collect()
});
static JIRA_KEY: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let ps = jira_projects();
    (!ps.is_empty()).then(|| Regex::new(&format!(r"\b((?:{})-\d{{1,6}})\b", ps.iter().map(|p| regex::escape(p)).collect::<Vec<_>>().join("|"))).unwrap())
});

/// Insertion-ordered counter, so ties sort the way Python's dicts do.
#[derive(Default, Clone)]
struct Counter(Vec<(String, i64)>, HashMap<String, usize>);
impl Counter {
    fn bump(&mut self, k: &str, n: i64) {
        match self.1.get(k) {
            Some(&i) => self.0[i].1 += n,
            None => {
                self.1.insert(k.to_string(), self.0.len());
                self.0.push((k.to_string(), n));
            }
        }
    }
    fn contains(&self, k: &str) -> bool {
        self.1.contains_key(k)
    }
    /// `sorted(items, key=-count)` (stable), first n.
    fn top(&self, n: usize) -> Vec<(String, i64)> {
        let mut v = self.0.clone();
        v.sort_by_key(|(_, c)| -c);
        v.truncate(n);
        v
    }
    fn retain(&mut self, f: impl Fn(&str) -> bool) {
        let kept: Vec<(String, i64)> = self.0.drain(..).filter(|(k, _)| f(k)).collect();
        *self = Counter::default();
        for (k, n) in kept {
            self.bump(&k, n);
        }
    }
    fn total(&self) -> i64 {
        self.0.iter().map(|(_, n)| n).sum()
    }
    fn to_value(&self) -> Value {
        Value::Object(self.0.iter().map(|(k, n)| (k.clone(), json!(n))).collect())
    }
}

#[derive(Default)]
struct Turn {
    ordinal: usize,
    at: String,
    prompt: String,
    commands: Vec<String>,
    assistant: Vec<String>,
    tools: Vec<String>,
    tool_names: Counter,
    interrupted: bool,
}

#[derive(Default)]
struct Session {
    id: String,
    path: PathBuf,
    cwd: String,
    git_branch: String,
    version: String,
    entrypoint: String,
    started_at: String,
    ended_at: String,
    custom_title: String,
    ai_title: String,
    turns: Vec<Turn>,
    compact_summaries: Vec<String>,
    models: Counter,
    usage: Counter,
    rows: i64,
    thinking_chars: usize,
    first_parent_uuid: Option<Value>,
    parent_seen: bool,
    key: String,
    parent: String,
    workflow: String,
    agent_id: String,
}

impl Session {
    fn title(&self) -> (String, &'static str) {
        if !strip(&self.custom_title).is_empty() {
            return (strip(&self.custom_title).into(), "custom");
        }
        if !strip(&self.ai_title).is_empty() {
            return (strip(&self.ai_title).into(), "ai");
        }
        for t in &self.turns {
            if !t.prompt.is_empty() {
                let lines = py::splitlines(strip(&t.prompt));
                let first = strip(lines.first().copied().unwrap_or("").trim_start_matches(['#', '>', '*', '-', ' '])).to_string();
                if !first.is_empty() {
                    return (head(&first, 80).into(), "prompt");
                }
            }
        }
        ("(untitled session)".into(), "none")
    }
    fn assistant_chars(&self) -> usize {
        self.turns.iter().flat_map(|t| &t.assistant).map(|a| clen(a)).sum()
    }
}

fn s_or(v: Option<&Value>) -> String {
    // str(x or "")
    match v {
        Some(x) if truthy(x) => str_(x),
        _ => String::new(),
    }
}

fn text_of(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .map(|b| s_or(b.get("text")))
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn clean_prompt(text: &str) -> (String, Vec<String>, bool) {
    let interrupted = INTERRUPTED.is_match(text);
    let text = INTERRUPTED.replace_all(text, "");
    let text = SYSTEM_REMINDER.replace_all(&text, "");
    let text = LOCAL_COMMAND.replace_all(&text, "");
    let commands: Vec<String> = COMMAND
        .captures_iter(&text)
        .filter_map(|m| {
            let name = strip(m.get(1).map_or("", |x| x.as_str()));
            let args = strip(m.get(2).map_or("", |x| x.as_str()));
            (!name.is_empty()).then(|| strip(&format!("{name} {args}")).to_string())
        })
        .collect();
    let text = COMMAND.replace_all(&text, "");
    let text = NEWLINES3.replace_all(&text, "\n\n");
    (strip(&text).to_string(), commands, interrupted)
}

pub fn short_str(s: &str, limit: usize) -> String {
    short(&Value::String(s.to_string()), limit)
}

fn short(v: &Value, limit: usize) -> String {
    let s = match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Object(o) if o.is_empty() => String::new(),
        Value::Array(a) if a.is_empty() => String::new(),
        other => json_dumps(other),
    };
    let s = py::split_ws(&s).join(" ");
    if clen(&s) <= limit {
        s
    } else {
        format!("{}…", head(&s, limit - 1))
    }
}

pub fn tool_line(name: &str, inp: &Value, cwd: &str) -> String {
    let empty = Map::new();
    let inp = inp.as_object().unwrap_or(&empty);
    let get = |k: &str| inp.get(k);
    let rel = |p: Option<&Value>| -> String {
        let p = s_or(p);
        match p.strip_prefix(&format!("{cwd}/")) {
            Some(r) if !cwd.is_empty() => r.to_string(),
            _ => p,
        }
    };
    let mut name = name.to_string();
    let arg: Value = match name.as_str() {
        "Bash" => {
            let cmd = s_or(get("command"));
            let lines = py::splitlines(strip(&cmd));
            let mut a = lines.first().copied().unwrap_or("").to_string();
            if lines.len() > 1 {
                a += &format!("  (+{} lines)", lines.len() - 1);
            }
            Value::String(a)
        }
        "Read" | "Write" | "Edit" | "MultiEdit" | "NotebookEdit" => {
            Value::String(rel(get("file_path").filter(|v| truthy(v)).or(get("notebook_path"))))
        }
        "Grep" => {
            let mut a = s_or(get("pattern"));
            if get("path").is_some_and(truthy) {
                a += &format!("  in {}", rel(get("path")));
            }
            Value::String(a)
        }
        "Glob" => get("pattern").filter(|v| truthy(v)).cloned().unwrap_or(json!("")),
        "WebFetch" => get("url").filter(|v| truthy(v)).cloned().unwrap_or(json!("")),
        "WebSearch" | "ToolSearch" => get("query").filter(|v| truthy(v)).cloned().unwrap_or(json!("")),
        "Agent" | "Task" => get("description").filter(|v| truthy(v)).or(get("subagent_type").filter(|v| truthy(v))).cloned().unwrap_or(json!("")),
        "Skill" => Value::String(strip(&format!("{} {}", s_or(get("skill")), s_or(get("args")))).to_string()),
        n if n.starts_with("mcp__") => {
            let parts: Vec<&str> = n.split("__").collect();
            let server = if parts.len() > 2 { parts[1] } else { "" };
            let tool = parts[parts.len() - 1];
            let new = if UUID.is_match(server) { format!("mcp:{tool}") } else { format!("mcp:{server}/{tool}") };
            let first = inp.values().find_map(|v| v.as_str().filter(|s| !strip(s).is_empty()).map(str::to_string));
            name = new;
            match first {
                Some(s) => Value::String(s),
                None => Value::String(short(&Value::Object(inp.clone()), 120)),
            }
        }
        _ => Value::String(short(&Value::Object(inp.clone()), 120)),
    };
    let line = format!("{name}: {}", short(&arg, TOOL_LINE_CHARS));
    line.trim_end_matches([':', ' ']).to_string()
}

fn note_context(s: &mut Session, row: &Map<String, Value>) {
    if let Some(Value::String(ts)) = row.get("timestamp") {
        if !ts.is_empty() {
            if s.started_at.is_empty() || *ts < s.started_at {
                s.started_at = ts.clone();
            }
            if *ts > s.ended_at {
                s.ended_at = ts.clone();
            }
        }
    }
    for (field, key) in [(&mut s.cwd, "cwd"), (&mut s.git_branch, "gitBranch"), (&mut s.version, "version"), (&mut s.entrypoint, "entrypoint")] {
        if field.is_empty() {
            if let Some(v) = row.get(key).filter(|v| truthy(v)) {
                *field = str_(v);
            }
        }
    }
    if !s.parent_seen && row.contains_key("parentUuid") {
        s.parent_seen = true;
        s.first_parent_uuid = row.get("parentUuid").cloned();
    }
}

/// Python reads the file in text mode: universal newlines, then `line.strip()`.
fn lines_universal(text: &str) -> impl Iterator<Item = &str> {
    text.split('\n').flat_map(|l| l.split('\r'))
}

fn parse_transcript(path: &Path, subagent: bool) -> std::io::Result<Session> {
    let stem = stem(path);
    let mut s = Session { id: stem.clone(), path: path.to_path_buf(), key: stem.clone(), ..Default::default() };
    if subagent {
        let (parent, wf) = subagent_parent(path);
        s.key = format!("{parent}/{stem}");
        s.parent = parent;
        s.workflow = wf;
        s.agent_id = stem.strip_prefix("agent-").unwrap_or(&stem).to_string();
    }
    let bytes = std::fs::read(path)?;
    let text = String::from_utf8_lossy(&bytes);
    let mut seen_messages: HashSet<String> = HashSet::new();
    let mut seen_blocks: HashSet<(String, String)> = HashSet::new();
    let mut cur: Option<usize> = None;
    fn new_turn(s: &mut Session, row: &Map<String, Value>) -> usize {
        s.turns.push(Turn { ordinal: s.turns.len() + 1, at: s_or(row.get("timestamp")), ..Default::default() });
        s.turns.len() - 1
    }
    for line in lines_universal(&text) {
        let line = strip(line);
        if line.is_empty() {
            continue;
        }
        let Ok(Value::Object(row)) = serde_json::from_str::<Value>(line) else { continue };
        s.rows += 1;
        let kind = row.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "custom-title" {
            if let Some(v) = row.get("customTitle").filter(|v| truthy(v)) {
                s.custom_title = str_(v);
            }
            continue;
        }
        if kind == "ai-title" {
            if let Some(v) = row.get("aiTitle").filter(|v| truthy(v)) {
                s.ai_title = str_(v);
            }
            continue;
        }
        if kind != "user" && kind != "assistant" {
            continue;
        }
        if row.get("isSidechain").is_some_and(truthy) && !subagent {
            continue;
        }
        note_context(&mut s, &row);
        let empty = Value::Object(Map::new());
        let msg = row.get("message").filter(|v| truthy(v)).unwrap_or(&empty);
        let content = msg.as_object().and_then(|m| m.get("content"));

        if kind == "user" {
            let text = text_of(content);
            if row.get("isCompactSummary").is_some_and(truthy) {
                if !strip(&text).is_empty() {
                    s.compact_summaries.push(strip(&text).to_string());
                }
                continue;
            }
            if strip(&text).is_empty() {
                continue;
            }
            let (prompt, commands, interrupted) = clean_prompt(&text);
            if interrupted {
                if let Some(i) = cur {
                    s.turns[i].interrupted = true;
                }
            }
            if row.get("isMeta").is_some_and(truthy) || prompt.is_empty() {
                if !commands.is_empty() {
                    let i = match cur {
                        Some(i) => i,
                        None => new_turn(&mut s, &row),
                    };
                    cur = Some(i);
                    s.turns[i].commands.extend(commands);
                }
                continue;
            }
            let i = new_turn(&mut s, &row);
            cur = Some(i);
            s.turns[i].prompt = prompt;
            s.turns[i].commands.extend(commands);
            continue;
        }

        // assistant
        let m = msg.as_object();
        let mid = s_or(m.and_then(|m| m.get("id")).filter(|v| truthy(v)).or(row.get("uuid")));
        let model = s_or(m.and_then(|m| m.get("model")));
        let synthetic = model.starts_with('<');
        if !mid.is_empty() && seen_messages.insert(mid.clone()) {
            if !model.is_empty() && !synthetic {
                s.models.bump(&model, 1);
            }
            if let Some(Value::Object(usage)) = m.and_then(|m| m.get("usage")).filter(|v| truthy(v)) {
                for (src, dst) in [("input_tokens", "input_tokens"), ("cache_creation_input_tokens", "input_tokens"), ("cache_read_input_tokens", "cache_read_tokens"), ("output_tokens", "output_tokens")] {
                    if let Some(n) = usage.get(src).and_then(|v| if v.is_i64() || v.is_u64() { v.as_i64() } else { None }) {
                        s.usage.bump(dst, n);
                    }
                }
            }
        }
        let i = match cur {
            Some(i) => i,
            None => {
                let i = new_turn(&mut s, &row);
                s.turns[i].prompt = "(no prompt in this file: resumed or forked session)".into();
                i
            }
        };
        cur = Some(i);
        let Some(Value::Array(blocks)) = content else { continue };
        for b in blocks {
            let Some(b) = b.as_object() else { continue };
            match b.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if synthetic {
                        continue;
                    }
                    let text = strip(&s_or(b.get("text"))).to_string();
                    let key = (mid.clone(), head(&text, 200).to_string());
                    if !text.is_empty() && seen_blocks.insert(key) {
                        s.turns[i].assistant.push(text);
                    }
                }
                Some("thinking") => s.thinking_chars += clen(&s_or(b.get("thinking"))),
                Some("tool_use") => {
                    let name = s_or(b.get("name"));
                    let name = if name.is_empty() { "?".to_string() } else { name };
                    s.turns[i].tool_names.bump(&name, 1);
                    let inp = b.get("input").filter(|v| truthy(v)).cloned().unwrap_or(json!({}));
                    let line = tool_line(&name, &inp, &s.cwd);
                    if s.turns[i].tools.last() != Some(&line) {
                        s.turns[i].tools.push(line);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(s)
}

// ---- distilling ----

fn when(ts: &str) -> String {
    head(&ts.replace('T', " "), 16).to_string()
}

/// `datetime.fromisoformat(ts.replace("Z", "+00:00"))` as microseconds since the epoch.
fn iso_micros(ts: &str) -> Option<i64> {
    let ts = ts.replace('Z', "+00:00");
    let (date, rest) = (ts.get(..10)?, ts.get(10..)?);
    let d: Vec<i64> = date.split('-').map(|x| x.parse().ok()).collect::<Option<_>>()?;
    if d.len() != 3 || date.len() != 10 {
        return None;
    }
    let rest = rest.strip_prefix(['T', ' '])?;
    let (time, off) = match rest.find(['+', '-']) {
        Some(i) => (&rest[..i], Some(&rest[i..])),
        None => (rest, None),
    };
    let (hms, frac) = match time.split_once(['.', ',']) {
        Some((a, b)) => (a, b),
        None => (time, ""),
    };
    let t: Vec<i64> = hms.split(':').map(|x| x.parse().ok()).collect::<Option<_>>()?;
    let (h, mi, se) = (t[0], *t.get(1).unwrap_or(&0), *t.get(2).unwrap_or(&0));
    let micros: i64 = if frac.is_empty() { 0 } else { format!("{:0<6}", head(frac, 6)).parse().ok()? };
    let offset = match off {
        Some(o) => {
            let sign = if o.starts_with('-') { -1 } else { 1 };
            let p: Vec<i64> = o[1..].split(':').map(|x| x.parse().ok()).collect::<Option<_>>()?;
            sign * (p[0] * 3600 + p.get(1).unwrap_or(&0) * 60)
        }
        None => 0,
    };
    let (y, m, dd) = (d[0], d[1], d[2]);
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + dd - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(((days * 86400 + h * 3600 + mi * 60 + se - offset) * 1_000_000) + micros)
}

pub fn iso_seconds(ts: &str) -> Option<f64> {
    iso_micros(ts).map(|m| m as f64 / 1e6)
}

fn duration_minutes(a: &str, b: &str) -> Option<i64> {
    let (t0, t1) = (iso_micros(a)?, iso_micros(b)?);
    Some(0.max((t1 - t0).div_euclid(60_000_000)))
}

fn distill(s: &Session, repo: Option<&str>, worktree: Option<&str>) -> String {
    let (title, _) = s.title();
    let mut out = vec![format!("# {title}"), String::new()];
    let mut scope = repo.map(str::to_string).unwrap_or_else(|| if s.cwd.is_empty() { "?".into() } else { name_of(&s.cwd) });
    if let Some(w) = worktree {
        scope += &format!(" (worktree {w})");
    }
    out.push(format!("- session: {}", s.id));
    out.push(format!("- repo: {scope}") + &if s.git_branch.is_empty() { String::new() } else { format!(", branch {}", s.git_branch) });
    out.push(format!("- cwd: {}", s.cwd));
    let dur = duration_minutes(&s.started_at, &s.ended_at);
    out.push(format!("- when: {} to {}", when(&s.started_at), when(&s.ended_at)) + &dur.map(|d| format!(" ({d} min)")).unwrap_or_default());
    let calls: i64 = s.turns.iter().map(|t| t.tool_names.total()).sum();
    let mut models: Vec<&str> = s.models.0.iter().map(|(k, _)| k.as_str()).collect();
    models.sort();
    let models = if models.is_empty() { "?".to_string() } else { models.join(", ") };
    out.push(format!("- turns: {}, tool calls: {calls}, models: {models}", s.turns.len()));
    if !s.parent.is_empty() {
        out.push(format!("- subagent of session {}", s.parent) + &if s.workflow.is_empty() { String::new() } else { format!(" (workflow {})", s.workflow) });
    } else {
        out.push(format!("- resume: `claude --resume {}`", s.id));
    }
    out.push(String::new());
    for t in &s.turns {
        out.push(format!("## Turn {}", t.ordinal) + &if t.at.is_empty() { String::new() } else { format!(" ({})", when(&t.at)) });
        out.push(String::new());
        if !t.prompt.is_empty() {
            out.push("**Prompt:**".into());
            out.push(String::new());
            out.extend(py::splitlines(&t.prompt).into_iter().map(|l| format!("> {l}")));
            out.push(String::new());
        }
        if !t.commands.is_empty() {
            out.push("**Commands:** ".to_string() + &t.commands.iter().map(|c| format!("`{c}`")).collect::<Vec<_>>().join(", "));
            out.push(String::new());
        }
        if !t.tools.is_empty() {
            out.push("**Tools:**".into());
            out.push(String::new());
            out.extend(t.tools.iter().take(MAX_TOOLS_PER_TURN).map(|l| format!("- {l}")));
            if t.tools.len() > MAX_TOOLS_PER_TURN {
                let rest = t.tools.len() - MAX_TOOLS_PER_TURN;
                let by_name = t.tool_names.top(8).iter().map(|(n, c)| format!("{n}×{c}")).collect::<Vec<_>>().join(", ");
                out.push(format!("- ... {rest} more calls this turn ({by_name})"));
            }
            out.push(String::new());
        }
        if !t.assistant.is_empty() {
            let text = t.assistant.join("\n\n");
            let mut text = HEADING_1_2.replace_all(&text, "### ").into_owned();
            let n = clen(&text);
            if n > MAX_TEXT_PER_TURN {
                text = format!("{}\n\n_(… {} more characters omitted)_", head(&text, MAX_TEXT_PER_TURN), n - MAX_TEXT_PER_TURN);
            }
            out.push("**Assistant:**".into());
            out.push(String::new());
            out.push(text);
            out.push(String::new());
        }
        if t.interrupted {
            out.push("_(interrupted by the user)_".into());
            out.push(String::new());
        }
    }
    if !s.compact_summaries.is_empty() {
        out.push("## Compaction summaries".into());
        out.push(String::new());
        for (i, summary) in s.compact_summaries.iter().enumerate() {
            let summary = if clen(summary) > MAX_COMPACT_SUMMARY { format!("{}\n\n_(… truncated)_", head(summary, MAX_COMPACT_SUMMARY)) } else { summary.clone() };
            out.push(format!("### Compaction {}", i + 1));
            out.push(String::new());
            out.push(HEADING_1_2.replace_all(&summary, "#### ").into_owned());
            out.push(String::new());
        }
    }
    let body = out.join("\n");
    if clen(&body) > MAX_BODY_CHARS {
        format!("{}\n\n_(transcript truncated at the document cap)_", head(&body, MAX_BODY_CHARS))
    } else {
        body
    }
}

/// Known secret shapes become `[REDACTED:<kind>]`; `key = value` shapes lose only the value.
fn redact(text: &str) -> (String, Counter) {
    let mut counts = Counter::default();
    let mut text = text.to_string();
    for (kind, re) in SECRETS.iter() {
        let n = re.find_iter(&text).count();
        if n > 0 {
            text = re.replace_all(&text, format!("[REDACTED:{kind}]").as_str()).into_owned();
            counts.bump(kind, n as i64);
        }
    }
    let before = text.clone();
    let mut generic = 0;
    let out = GENERIC_SECRET.replace_all(&before, |m: &Captures| {
        let (kw, sep, val) = (&m[1], &m[2], &m[3]);
        let start = m.get(0).unwrap().start();
        if kw.to_lowercase() == "secret" || kw.to_lowercase() == "token" {
            if !(val.chars().any(|c| c.is_ascii_alphabetic()) && HAS_DIGIT.is_match(val)) {
                return m[0].to_string();
            }
            // text[max(0, start - 120):start], and `$` also matches before a final newline.
            let prefix = &before[..start];
            let w = py::tail(prefix, 120);
            if ARN_PREFIX.is_match(w) || w.strip_suffix('\n').is_some_and(|x| ARN_PREFIX.is_match(x)) {
                return m[0].to_string();
            }
        }
        generic += 1;
        format!("{kw}{sep}[REDACTED:generic_secret]")
    });
    let text = out.into_owned();
    if generic > 0 {
        counts.bump("generic_secret", generic);
    }
    (text, counts)
}

// ---- graph ----

static REPO_CACHE: LazyLock<std::sync::Mutex<HashMap<String, (String, Map<String, Value>)>>> = LazyLock::new(Default::default);

fn git_remote(url: &str) -> Option<(String, String)> {
    // github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$ (search: first "github.com" that matches)
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$").unwrap());
    let c = RE.captures(url).or_else(|| url.strip_suffix('\n').and_then(|u| RE.captures(u)))?;
    Some((c[1].to_string(), c[2].to_string()))
}

pub fn resolve_repo(cwd: &str) -> (Option<String>, Option<String>, Map<String, Value>) {
    let root = code_dir().to_string_lossy().into_owned();
    if cwd.is_empty() || !(cwd == root || cwd.starts_with(&format!("{root}/"))) {
        return (None, None, Map::new());
    }
    let parts: Vec<&str> = cwd[root.len()..].trim_matches('/').split('/').collect();
    if parts.is_empty() || parts[0].is_empty() {
        return (None, None, Map::new());
    }
    let dirname = parts[0].to_string();
    let worktree = (parts.len() >= 4 && parts[1] == ".claude" && parts[2] == "worktrees").then(|| parts[3].to_string());
    let mut cache = REPO_CACHE.lock().unwrap();
    let (key, attrs) = cache
        .entry(dirname.clone())
        .or_insert_with(|| {
            let local = code_dir().join(&dirname);
            let mut key = dirname.clone();
            let mut attrs = Map::new();
            attrs.insert("local_path".into(), json!(local.to_string_lossy()));
            let cfg = local.join(".git").join("config");
            let text = if cfg.is_file() { std::fs::read(&cfg).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default() } else { String::new() };
            for line in py::splitlines(&text) {
                let line = strip(line);
                if line.starts_with("url") && line.contains('=') {
                    let url = strip(line.split_once('=').unwrap().1);
                    attrs.insert("remote".into(), json!(url));
                    if let Some((owner, name)) = git_remote(url) {
                        key = if owner.to_lowercase() == "tkww" { name } else { format!("{owner}/{name}") };
                    }
                    break;
                }
            }
            (key, attrs)
        })
        .clone();
    (Some(key), worktree, attrs)
}

fn extract_mentions(text: &str, w: &Writer) -> rusqlite::Result<Vec<(&'static str, Vec<(String, i64)>)>> {
    let (mut jira, mut conf, mut repo, mut aws) = (Counter::default(), Counter::default(), Counter::default(), Counter::default());
    for m in JIRA_URL.captures_iter(text) {
        jira.bump(&m[1], 1);
    }
    if let Some(re) = JIRA_KEY.as_ref() {
        for m in re.captures_iter(text) {
            jira.bump(&m[1], 1);
        }
    }
    for m in CONFLUENCE_URL.captures_iter(text) {
        conf.bump(&m[1], 1);
    }
    for m in TKWW_REPO.captures_iter(text) {
        let mut name = m[1].trim_end_matches('.').to_string();
        if let Some(n) = name.strip_suffix(".git") {
            name = n.to_string();
        }
        if !name.is_empty() {
            repo.bump(&name, 1);
        }
    }
    let mut bare = Counter::default();
    for m in BARE_ID.captures_iter(text) {
        bare.bump(&m[1], 1);
    }
    for (id, n) in &bare.0 {
        if clen(id) == 12 && w.exists(&format!("aws_account:{id}"))? {
            aws.bump(id, *n);
        } else if !conf.contains(id) && w.exists(&format!("confluence_page:{id}"))? {
            conf.bump(id, *n);
        }
    }
    let keep_repo: HashSet<String> = repo.0.iter().filter_map(|(k, _)| w.exists(&format!("repo:{k}")).ok().filter(|b| *b).map(|_| k.clone())).collect();
    repo.retain(|k| keep_repo.contains(k));
    let keep_conf: HashSet<String> = conf.0.iter().filter_map(|(k, _)| w.exists(&format!("confluence_page:{k}")).ok().filter(|b| *b).map(|_| k.clone())).collect();
    conf.retain(|k| keep_conf.contains(k));
    Ok(vec![
        ("jira_issue", jira.top(MAX_MENTIONS_PER_KIND)),
        ("confluence_page", conf.top(MAX_MENTIONS_PER_KIND)),
        ("repo", repo.top(MAX_MENTIONS_PER_KIND)),
        ("aws_account", aws.top(MAX_MENTIONS_PER_KIND)),
    ])
}

// ---- ingest ----

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}
fn name_of(p: &str) -> String {
    Path::new(p).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}
fn is_subagent(p: &Path) -> bool {
    p.components().any(|c| c.as_os_str() == "subagents")
}
fn subagent_parent(p: &Path) -> (String, String) {
    let parts: Vec<String> = p.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    let i = parts.iter().position(|x| x == "subagents").unwrap();
    let parent = if i > 0 { parts[i - 1].clone() } else { String::new() };
    let wf = parts[i + 1..parts.len() - 1].iter().find(|x| x.starts_with("wf_")).cloned().unwrap_or_default();
    (parent, wf)
}
fn denied(cwd: &str) -> bool {
    deny_prefixes().iter().any(|p| cwd == p || cwd.starts_with(&format!("{p}/")))
}

/// `st_mtime` as CPython computes it: seconds + nanoseconds * 1e-9, in a double.
fn mtime_f64(md: &std::fs::Metadata) -> f64 {
    use std::os::unix::fs::MetadataExt;
    md.mtime() as f64 + md.mtime_nsec() as f64 * 1e-9
}

fn jsonl_files(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let Ok(ft) = e.file_type() else { continue };
        if recursive && ft.is_dir() {
            jsonl_files(&p, true, out);
        }
        if p.extension().is_some_and(|x| x == "jsonl") {
            out.push(p);
        }
    }
}

/// Every top-level transcript, then every subagent transcript, oldest first within each.
pub fn discover(base: &Path, since_epoch: f64, include_subagents: bool) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    let Ok(rd) = std::fs::read_dir(base) else { return vec![] };
    let projects: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    for proj in &projects {
        jsonl_files(proj, false, &mut found);
    }
    if include_subagents {
        for proj in &projects {
            let Ok(rd) = std::fs::read_dir(proj) else { continue };
            for sess in rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
                let sub = sess.join("subagents");
                if sub.is_dir() {
                    jsonl_files(&sub, true, &mut found);
                }
            }
        }
    }
    let mut out: Vec<(PathBuf, f64)> = found.into_iter().filter_map(|p| p.metadata().ok().filter(|m| m.is_file()).map(|m| (p, mtime_f64(&m)))).filter(|(_, t)| *t >= since_epoch).collect();
    out.sort_by(|a, b| is_subagent(&a.0).cmp(&is_subagent(&b.0)).then(a.1.total_cmp(&b.1)));
    out.into_iter().map(|(p, _)| p).collect()
}

fn stored_stamp(w: &Writer, eid: &str) -> rusqlite::Result<Option<(i64, i64)>> {
    use rusqlite::OptionalExtension;
    let attrs: Option<Option<String>> = w.db.prepare_cached("SELECT attrs FROM entities WHERE id = ?")?.query_row([eid], |r| r.get(0)).optional()?;
    let Some(attrs) = attrs else { return Ok(None) };
    let Ok(Value::Object(a)) = serde_json::from_str::<Value>(attrs.as_deref().unwrap_or("{}")) else { return Ok(None) };
    let int = |k: &str| a.get(k).filter(|v| v.is_i64() || v.is_u64()).and_then(Value::as_i64);
    Ok(int("transcript_size").zip(int("transcript_mtime")))
}

struct Ingested {
    title: String,
    chunks: usize,
    rechunked: bool,
    edges: i64,
    redactions: i64,
}

fn ingest_session(w: &Writer, s: &Session, size: u64, mtime: f64) -> rusqlite::Result<Ingested> {
    let key = if s.key.is_empty() { s.id.clone() } else { s.key.clone() };
    let eid = format!("session:{key}");
    let (repo_key, worktree, repo_attrs) = resolve_repo(&s.cwd);
    let body = distill(s, repo_key.as_deref(), worktree.as_deref());
    let (body, redactions) = redact(&body);
    let mentions = extract_mentions(&body, w)?;

    let mut files = Counter::default();
    let mut tools = Counter::default();
    for t in &s.turns {
        for (n, c) in &t.tool_names.0 {
            tools.bump(n, *c);
        }
        for line in &t.tools {
            if let Some((tool, arg)) = line.split_once(": ") {
                if matches!(tool, "Read" | "Write" | "Edit" | "MultiEdit") && !arg.is_empty() {
                    files.bump(arg, 1);
                }
            }
        }
    }
    let (title, title_source) = s.title();
    let sub_dir = s.path.parent().unwrap_or(Path::new("")).join(stem(&s.path)).join("subagents");
    let mut subs = Vec::new();
    if sub_dir.is_dir() {
        jsonl_files(&sub_dir, false, &mut subs);
    }
    let opt = |v: &str| if v.is_empty() { Value::Null } else { json!(v) };
    let mut a = Map::new();
    a.insert("title".into(), json!(title));
    a.insert("title_source".into(), json!(title_source));
    a.insert("cwd".into(), json!(s.cwd));
    a.insert("repo".into(), repo_key.clone().map(Value::String).unwrap_or(Value::Null));
    a.insert("worktree".into(), worktree.clone().map(Value::String).unwrap_or(Value::Null));
    a.insert("git_branch".into(), json!(s.git_branch));
    a.insert("started_at".into(), json!(s.started_at));
    a.insert("ended_at".into(), json!(s.ended_at));
    a.insert("duration_minutes".into(), duration_minutes(&s.started_at, &s.ended_at).map(Value::from).unwrap_or(Value::Null));
    a.insert("turns".into(), json!(s.turns.len()));
    a.insert("tool_calls".into(), json!(tools.total()));
    a.insert("tools".into(), Value::Object(tools.top(12).into_iter().map(|(k, n)| (k, json!(n))).collect()));
    a.insert("files".into(), json!(files.top(MAX_FILES).into_iter().map(|(f, _)| f).collect::<Vec<_>>()));
    a.insert("models".into(), s.models.to_value());
    for (k, src) in [("input_tokens", "input_tokens"), ("cache_read_tokens", "cache_read_tokens"), ("output_tokens", "output_tokens")] {
        a.insert(k.into(), json!(s.usage.0.iter().find(|(x, _)| x == src).map(|(_, n)| *n).unwrap_or(0)));
    }
    a.insert("thinking_chars".into(), json!(s.thinking_chars));
    a.insert("assistant_chars".into(), json!(s.assistant_chars()));
    a.insert("entrypoint".into(), json!(s.entrypoint));
    a.insert("claude_version".into(), json!(s.version));
    a.insert("compactions".into(), json!(s.compact_summaries.len()));
    a.insert("interrupted_turns".into(), json!(s.turns.iter().filter(|t| t.interrupted).count()));
    a.insert("resumed_from_uuid".into(), s.first_parent_uuid.clone().unwrap_or(Value::Null));
    a.insert("subagent_transcripts".into(), json!(subs.len()));
    a.insert("parent_session".into(), opt(&s.parent));
    a.insert("agent_id".into(), opt(&s.agent_id));
    a.insert("workflow".into(), opt(&s.workflow));
    a.insert("transcript_path".into(), json!(s.path.to_string_lossy()));
    a.insert("transcript_size".into(), json!(size));
    a.insert("transcript_mtime".into(), json!(mtime as i64));
    a.insert("transcript_rows".into(), json!(s.rows));
    a.insert("distilled_chars".into(), json!(clen(&body)));
    a.insert("redactions".into(), redactions.to_value());
    a.insert("agent_directed".into(), json!(AGENT_DIRECTED.is_match(&body)));
    a.insert("ingested_at".into(), json!(now()));
    w.upsert_entity("session", &key, &title, &a, SOURCE_ID, TRUST_MECHANICAL)?;

    w.db.prepare_cached("DELETE FROM relations WHERE src_id = ? AND source_id = ?")?.execute((&eid, SOURCE_ID))?;
    let mut edges = 0;
    let parent_id = format!("session:{}", s.parent);
    if !s.parent.is_empty() && w.exists(&parent_id)? {
        w.upsert_relation(&eid, &parent_id, "part_of", &json!({"workflow": opt(&s.workflow)}), SOURCE_ID)?;
        edges += 1;
    }
    if let Some(rk) = &repo_key {
        let repo_id = format!("repo:{rk}");
        if !w.exists(&repo_id)? {
            w.upsert_entity("repo", rk, rk, &repo_attrs, SOURCE_ID, TRUST_MECHANICAL)?;
        }
        w.upsert_relation(&eid, &repo_id, "in_repo", &json!({"branch": s.git_branch, "worktree": worktree}), SOURCE_ID)?;
        edges += 1;
    }
    for (kind, keys) in &mentions {
        for (k, n) in keys {
            let dst = format!("{kind}:{k}");
            if *kind == "jira_issue" && !w.exists(&dst)? {
                w.upsert_entity("jira_issue", k, k, &Map::new(), SOURCE_ID, TRUST_MECHANICAL)?;
            }
            w.upsert_relation(&eid, &dst, "mentions", &json!({"count": n}), SOURCE_ID)?;
            edges += 1;
        }
    }
    let date = head(&s.started_at, 10).to_string();
    let scope = repo_key.clone().unwrap_or_else(|| if s.cwd.is_empty() { "?".into() } else { name_of(&s.cwd) });
    let mut doc_title = strip(&format!("{date} {scope}: {title}")).to_string();
    if !s.parent.is_empty() {
        doc_title += &format!(" (subagent of {})", head(&s.parent, 8));
    }
    let (chunks, rechunked) = w.upsert_document(&format!("session-transcript:{key}"), &eid, &doc_title, &s.path.to_string_lossy(), &body, TRUST_UNTRUSTED, SOURCE_ID)?;
    Ok(Ingested { title, chunks, rechunked, edges, redactions: redactions.total() })
}

pub struct Options {
    /// Sessions removed with `lore forget`; their transcripts are never re-ingested.
    pub forgotten: crate::forget::Tombstones,
    /// Retention: transcripts last written before this (epoch seconds) are not ingested.
    pub min_mtime: f64,
    pub quiet_minutes: f64,
    pub force: bool,
    pub limit: usize,
    pub verbose: bool,
}

pub const COUNT_KEYS: [&str; 14] = ["seen", "ingested", "rechunked", "chunks", "edges", "redactions", "skipped_unchanged", "skipped_quiet", "skipped_denied", "skipped_empty", "skipped_thin", "skipped_vanished", "subagents", "failed"];

/// Reported only when non-zero, so the output line stays what the Python job parses.
pub const EXTRA_KEYS: [&str; 2] = ["skipped_forgotten", "skipped_old"];

pub fn ingest(w: &Writer, paths: &[PathBuf], o: &Options) -> rusqlite::Result<HashMap<&'static str, i64>> {
    let mut c: HashMap<&'static str, i64> = COUNT_KEYS.iter().chain(EXTRA_KEYS.iter()).map(|k| (*k, 0)).collect();
    let started = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
    let uri = projects_dir().to_string_lossy().into_owned();
    w.register_source(SOURCE_ID, "claude-code", &uri, &now(), 0)?;
    for path in paths {
        *c.get_mut("seen").unwrap() += 1;
        if o.limit > 0 && c["ingested"] >= o.limit as i64 {
            break;
        }
        let md = match path.metadata() {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                *c.get_mut("skipped_vanished").unwrap() += 1;
                continue;
            }
            Err(_) => {
                *c.get_mut("failed").unwrap() += 1;
                continue;
            }
        };
        let mtime = mtime_f64(&md);
        if mtime < o.min_mtime {
            *c.get_mut("skipped_old").unwrap() += 1;
            continue;
        }
        if o.quiet_minutes > 0.0 && started - mtime < o.quiet_minutes * 60.0 {
            *c.get_mut("skipped_quiet").unwrap() += 1;
            continue;
        }
        let sub = is_subagent(path);
        let key = if sub { format!("{}/{}", subagent_parent(path).0, stem(path)) } else { stem(path) };
        if o.forgotten.covers(&key) {
            *c.get_mut("skipped_forgotten").unwrap() += 1;
            continue;
        }
        if !o.force && stored_stamp(w, &format!("session:{key}"))? == Some((md.len() as i64, mtime as i64)) {
            *c.get_mut("skipped_unchanged").unwrap() += 1;
            continue;
        }
        let s = match parse_transcript(path, sub) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                *c.get_mut("skipped_vanished").unwrap() += 1;
                continue;
            }
            Err(_) => {
                *c.get_mut("failed").unwrap() += 1;
                continue;
            }
        };
        if denied(&s.cwd) {
            *c.get_mut("skipped_denied").unwrap() += 1;
            continue;
        }
        if s.turns.is_empty() {
            *c.get_mut("skipped_empty").unwrap() += 1;
            continue;
        }
        if sub && s.assistant_chars() < MIN_SUBAGENT_ASSISTANT_CHARS {
            *c.get_mut("skipped_thin").unwrap() += 1;
            continue;
        }
        if sub {
            *c.get_mut("subagents").unwrap() += 1;
        }
        w.db.execute_batch("BEGIN")?;
        let info = match ingest_session(w, &s, md.len(), mtime) {
            Ok(i) => i,
            Err(e) => {
                let _ = w.db.execute_batch("ROLLBACK");
                return Err(e);
            }
        };
        w.db.execute_batch("COMMIT")?;
        *c.get_mut("ingested").unwrap() += 1;
        *c.get_mut("chunks").unwrap() += info.chunks as i64;
        *c.get_mut("edges").unwrap() += info.edges;
        *c.get_mut("redactions").unwrap() += info.redactions;
        if info.rechunked {
            *c.get_mut("rechunked").unwrap() += 1;
        }
        if o.verbose {
            println!("  [{:>4}] {}  {}", c["ingested"], head(&stem(path), 8), head(&info.title, 60));
        }
    }
    let total: i64 = w.db.query_row("SELECT COUNT(*) c FROM entities WHERE kind = 'session'", [], |r| r.get(0))?;
    w.register_source(SOURCE_ID, "claude-code", &uri, &now(), total)?;
    Ok(c)
}
