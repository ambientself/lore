//! lore: one binary for the DevEx knowledge store. Phase 1 serves the existing store read-only
//! over MCP stdio. Six of its seven tools match the output of the Python server it replaces.

mod base;
mod bge;
mod embed;
mod forget;
mod py;
mod retrieval;
mod sessions;
mod stats;
mod store;
mod summaries;
mod tools;

use serde_json::{json, Map, Value};
use std::io::{BufRead, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

const PROTOCOL_VERSION: &str = "2025-06-18";

fn default_db_path() -> PathBuf {
    if let Some(p) = std::env::var_os("KB_DB").filter(|v| !v.is_empty()) {
        return expand(PathBuf::from(p));
    }
    let base = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(|p| expand(PathBuf::from(p)))
        .unwrap_or_else(|| home().join(".local").join("state"));
    base.join("devex-knowledge").join("knowledge.db")
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}

fn expand(p: PathBuf) -> PathBuf {
    match p.strip_prefix("~") {
        Ok(rest) => home().join(rest),
        Err(_) => p,
    }
}

fn usage_log_path() -> PathBuf {
    match std::env::var_os("KB_USAGE_LOG").filter(|v| !v.is_empty()) {
        Some(p) => expand(PathBuf::from(p)),
        None => default_db_path().parent().unwrap().join("calls.jsonl"),
    }
}

/// One line per tool call. Logging must never break a call.
fn log_call(client: &str, name: &str, args: &Map<String, Value>, text: &str, is_error: bool, ms: f64) {
    let args: Map<String, Value> = args.iter().map(|(k, v)| (k.clone(), Value::String(py::take(&py::str_(v), 500)))).collect();
    let rec = json!({"ts": py::utc_now_iso(), "client": client, "tool": name, "args": args,
                     "outcome": tools::outcome(text, is_error), "ms": (ms * 10.0).round() / 10.0, "bytes": text.len()});
    let p = usage_log_path();
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let _ = f.write_all(format!("{rec}\n").as_bytes());
    }
}

fn mcp(path: PathBuf) -> i32 {
    if !path.exists() {
        // A new install has no store yet: create an empty one so the server starts; the
        // first sync fills it.
        let _ = std::fs::create_dir_all(path.parent().unwrap());
        if let Err(e) = store::Writer::open(&path) {
            eprintln!("cannot create {}: {e}", path.display());
            return 1;
        }
    }
    // D2: a timer keeps a long session synced; the SessionStart hook covers the start.
    if std::env::var_os("LORE_NO_TIMER").is_none() {
        let db = path.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(600));
            spawn_sync(&db);
        });
    }
    let store = match retrieval::Store::open(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot open {}: {e}", path.display());
            return 1;
        }
    };
    let mut client = "unknown".to_string();
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let mut send = |v: Value| {
        let _ = writeln!(out, "{v}");
        let _ = out.flush();
    };
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(line) else { continue };
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let params = msg.get("params").filter(|p| py::truthy(p)).cloned().unwrap_or(json!({}));
        match method {
            "initialize" => {
                client = params.get("clientInfo").and_then(|c| c.get("name")).filter(|n| py::truthy(n)).map(py::str_).unwrap_or_else(|| "unknown".into());
                let pv = params.get("protocolVersion").filter(|p| py::truthy(p)).cloned().unwrap_or(json!(PROTOCOL_VERSION));
                send(json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": pv, "capabilities": {"tools": {}},
                    "serverInfo": {"name": "lore", "version": env!("CARGO_PKG_VERSION")}}}));
            }
            "notifications/initialized" | "notifications/cancelled" => {}
            "ping" => send(json!({"jsonrpc": "2.0", "id": id, "result": {}})),
            "tools/list" => send(json!({"jsonrpc": "2.0", "id": id, "result": {"tools": tools::tools()}})),
            "tools/call" => {
                let name = params.get("name").filter(|n| py::truthy(n)).map(py::str_).unwrap_or_default();
                let args = params.get("arguments").and_then(Value::as_object).cloned().unwrap_or_default();
                let t = Instant::now();
                let (text, is_error) = tools::call(&store, &name, &args);
                log_call(&client, &name, &args, &text, is_error, t.elapsed().as_secs_f64() * 1000.0);
                send(json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": text}], "isError": is_error}}));
            }
            _ => {
                if !id.is_null() {
                    let m = msg.get("method").map(py::str_).unwrap_or_else(|| "None".into());
                    send(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("Method not found: {m}")}}));
                }
            }
        }
    }
    0
}

/// `lore sync`: sweep Claude Code transcripts into the store. The only writer, so it holds an
/// exclusive lock beside the store; a second sync skips (or waits with --wait).
fn sync(argv: &[String]) -> i32 {
    let mut db = default_db_path();
    let mut projects = sessions::projects_dir();
    let mut paths: Option<Vec<PathBuf>> = None;
    let (mut since, mut quiet, mut force, mut limit, mut subagents, mut verbose, mut wait) = (0.0f64, 0.0f64, false, 0usize, true, false, false);
    let mut embed_limit: Option<usize> = Some(4000);
    let (mut if_stale, mut background) = (0.0f64, false);
    let mut retain_days: f64 = std::env::var("LORE_RETAIN_DAYS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let mut i = 0;
    let val = |i: usize| argv.get(i + 1).cloned().unwrap_or_default();
    while i < argv.len() {
        match argv[i].as_str() {
            "--db" => { db = expand(PathBuf::from(val(i))); i += 1; }
            "--projects-dir" => { projects = expand(PathBuf::from(val(i))); i += 1; }
            "--since" => {
                let v = val(i);
                let t = if v.contains('T') { v.clone() } else { format!("{v}T00:00:00+00:00") };
                match sessions::iso_seconds(&t) { Some(s) => since = s, None => { eprintln!("lore sync: bad --since {v}"); return 2; } }
                i += 1;
            }
            "--quiet-minutes" => { quiet = val(i).parse().unwrap_or(0.0); i += 1; }
            "--limit" => { limit = val(i).parse().unwrap_or(0); i += 1; }
            "--embed-limit" => { embed_limit = val(i).parse().ok(); i += 1; }
            "--no-embed" => embed_limit = None,
            "--retain-days" => { retain_days = val(i).parse().unwrap_or(0.0); i += 1; }
            "--force" => force = true,
            "--no-subagents" => subagents = false,
            "--verbose" => verbose = true,
            "--wait" => wait = true,
            "--if-stale" => { if_stale = val(i).parse().unwrap_or(10.0); i += 1; }
            "--background" => background = true,
            "--paths" => {
                let mut v = Vec::new();
                while i + 1 < argv.len() && !argv[i + 1].starts_with("--") { v.push(expand(PathBuf::from(&argv[i + 1]))); i += 1; }
                paths = Some(v);
            }
            other => { eprintln!("lore sync: unknown argument {other}"); return 2; }
        }
        i += 1;
    }
    let _ = std::fs::create_dir_all(db.parent().unwrap());
    let lock = match std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(db.with_extension("sync.lock")) {
        Ok(f) => f,
        Err(e) => { eprintln!("lore sync: cannot open lock: {e}"); return 1; }
    };
    if wait {
        if let Err(e) = lock.lock() { eprintln!("lore sync: lock failed: {e}"); return 1; }
    } else if lock.try_lock().is_err() {
        if if_stale == 0.0 {
            println!("lore sync: another sync is running; skipped");
        }
        return 0;
    }
    // --if-stale N: skip when a sync started under N minutes ago. The hook and the server
    // timer both call this, so many sessions cause at most one sync per interval.
    let stamp = state_dir(&db).join("sync.stamp");
    if if_stale > 0.0 {
        let age = std::fs::metadata(&stamp).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if age.is_some_and(|a| a.as_secs_f64() < if_stale * 60.0) {
            return 0;
        }
    }
    let _ = std::fs::create_dir_all(state_dir(&db));
    let _ = std::fs::write(&stamp, py::utc_now_iso());
    let rc = sync_locked(&db, &projects, paths, since, subagents, retain_days, quiet, force, limit, verbose, embed_limit);
    drop(lock);
    // A background sync also runs one bounded summary batch, only if the user opted in (D6).
    if background && state_dir(&db).join("summaries.enabled").exists() {
        let _ = summarize(&["--db".into(), db.to_string_lossy().into_owned()]);
    }
    rc
}

#[allow(clippy::too_many_arguments)]
fn sync_locked(db: &std::path::Path, projects: &std::path::Path, paths: Option<Vec<PathBuf>>, since: f64, subagents: bool, retain_days: f64, quiet: f64, force: bool, limit: usize, verbose: bool, embed_limit: Option<usize>) -> i32 {
    let db = db.to_path_buf();
    let paths = paths.unwrap_or_else(|| sessions::discover(projects, since, subagents));
    let w = match store::Writer::open(&db) {
        Ok(w) => w,
        Err(e) => { eprintln!("lore sync: cannot open {}: {e}", db.display()); return 1; }
    };
    let mut min_mtime = 0.0;
    if retain_days > 0.0 {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
        min_mtime = now - retain_days * 86400.0;
        let cutoff = py::iso_from_epoch(min_mtime as i64)[..19].to_string();
        match forget::prune(&w, &notes_dir(&db), min_mtime as i64) {
            Ok(r) if r.sessions > 0 => println!("retention: removed {} session(s) last written before {cutoff} ({} findings, {} chunks)", r.sessions, r.findings, r.chunks),
            Ok(_) => {}
            Err(e) => { eprintln!("lore sync: retention failed: {e}"); return 1; }
        }
    }
    let o = sessions::Options { forgotten: forget::Tombstones::load(&state_dir(&db)), min_mtime, quiet_minutes: quiet, force, limit, verbose };
    match sessions::ingest(&w, &paths, &o) {
        Ok(c) => {
            let extra: String = sessions::EXTRA_KEYS.iter().filter(|k| c[*k] > 0).map(|k| format!("  {k}={}", c[k])).collect();
            println!("claude-sessions: {}{extra}", sessions::COUNT_KEYS.iter().map(|k| format!("{k}={}", c[k])).collect::<Vec<_>>().join("  "));
            // Embeddings are best-effort: without the model, keyword and graph search still work.
            if let Some(n) = embed_limit {
                match embed::embed_store(&w, n) {
                    Ok((pending, done)) => println!("embed: model={} pending={pending} embedded={done}", embed::MODEL),
                    Err(e) => println!("embed: skipped ({e})"),
                }
            }
            if c["failed"] > 0 { 1 } else { 0 }
        }
        Err(e) => { eprintln!("lore sync: {e}"); 1 }
    }
}

fn state_dir(db: &std::path::Path) -> PathBuf {
    db.parent().unwrap().join("lore")
}

/// Where summary notes are written: `LORE_NOTES_DIR`, else beside the store.
fn notes_dir(db: &std::path::Path) -> PathBuf {
    std::env::var_os("LORE_NOTES_DIR").filter(|v| !v.is_empty()).map(|p| expand(PathBuf::from(p))).unwrap_or_else(|| state_dir(db).join("summaries"))
}

/// `lore base build`: the org facts (repos, Terraform consumers, READMEs), fetched with `gh`,
/// written as TSVs and loaded into a store. Each step runs even if an earlier one failed.
fn base_build(argv: &[String]) -> i32 {
    let mut db = default_db_path();
    let mut out: Option<PathBuf> = None;
    let mut state: Option<PathBuf> = None;
    let mut steps = "repos,tf,ingest,readmes".to_string();
    let (mut org, mut topic) = ("tkww".to_string(), "zone-developer-experience".to_string());
    let (mut seed, mut tf_seed, mut tf_repos): (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) = (None, None, None);
    let (mut ttl, mut jobs, mut readme_limit) = (7u64, 10usize, 0usize);
    let mut i = 0;
    let val = |i: usize| argv.get(i + 1).cloned().unwrap_or_default();
    while i < argv.len() {
        let p = |i: usize| Some(expand(PathBuf::from(val(i))));
        match argv[i].as_str() {
            "--db" => db = expand(PathBuf::from(val(i))),
            "--out" => out = p(i),
            "--state" => state = p(i),
            "--steps" => steps = val(i),
            "--org" => org = val(i),
            "--topic" => topic = val(i),
            "--seed" => seed = p(i),
            "--tf-seed" => tf_seed = p(i),
            "--tf-repos" => tf_repos = p(i),
            "--tree-ttl" => ttl = val(i).parse().unwrap_or(7),
            "--jobs" => jobs = val(i).parse().unwrap_or(10),
            "--readme-limit" => readme_limit = val(i).parse().unwrap_or(0),
            other => { eprintln!("lore base build: unknown argument {other}"); return 2; }
        }
        i += 2;
    }
    let state = state.unwrap_or_else(|| state_dir(&db));
    let out = out.unwrap_or_else(|| state.join("base"));
    let want = |s: &str| steps.split(',').any(|x| x.trim() == s);
    let mut failed = Vec::new();
    let mut report = |name: &'static str, r: Result<String, String>| match r {
        Ok(m) => println!("{m}"),
        Err(e) => { eprintln!("lore base build: {name}: {e}"); failed.push(name); }
    };
    if want("repos") {
        report("repos", base::build_repos(&base::RepoOpts { org: org.clone(), topic: topic.clone(), seed: seed.clone(), chunk: 40, out: out.clone() }));
    }
    if want("tf") {
        report("tf", base::build_tf(&base::TfOpts {
            org: org.clone(), out: out.clone(), state: state.clone(), repos_file: tf_repos.clone(), seed: tf_seed.clone(),
            ttl_days: ttl, jobs, sleep: 0.15, batch: 60, fetch_sleep: 0.4, min_pct: 90, max_unscanned_pct: 5, headroom: 500,
        }));
    }
    let (ing_repos, ing_tf) = (want("ingest") || want("ingest-repos"), want("ingest") || want("ingest-tf"));
    if ing_repos || ing_tf || want("readmes") {
        let w = match store::Writer::open(&db) {
            Ok(w) => w,
            Err(e) => { eprintln!("lore base build: cannot open {}: {e}", db.display()); return 1; }
        };
        let txn = |f: &dyn Fn() -> Result<String, String>| -> Result<String, String> {
            w.db.execute_batch("BEGIN").map_err(|e| e.to_string())?;
            match f() {
                Ok(m) => { w.db.execute_batch("COMMIT").map_err(|e| e.to_string())?; Ok(m) }
                Err(e) => { let _ = w.db.execute_batch("ROLLBACK"); Err(e) }
            }
        };
        let fmt = |k: &str, c: Vec<(&str, String)>| format!("{k}: {}", c.iter().map(|(a, b)| format!("{a}={b}")).collect::<Vec<_>>().join("  "));
        if ing_repos {
            report("ingest repos", txn(&|| base::ingest_repos(&w, &out.join("repos.tsv")).map(|c| fmt("github-repos", c))));
        }
        if ing_tf {
            report("ingest terraform", txn(&|| base::ingest_terraform(&w, &out.join("tf-consumers.tsv"), &org).map(|c| fmt("terraform-consumers", c))));
        }
        if want("readmes") {
            report("readmes", txn(&|| {
                let mut repos = base::repos_from_store(&w).map_err(|e| e.to_string())?;
                if readme_limit > 0 { repos.truncate(readme_limit); }
                eprintln!("readmes: scope {} repo(s)", repos.len());
                base::ingest_readmes(&w, &repos, &org).map(|c| fmt("repo-readmes", c.into_iter().map(|(k, v)| (k, v.to_string())).collect()))
            }));
        }
    }
    if failed.is_empty() { 0 } else { eprintln!("lore base build: failed: {}", failed.join(", ")); 1 }
}

/// Starts `lore sync --if-stale 10 --background` detached, in its own process group, with
/// output appended to `<state>/sync.log`. Never waits for it.
fn spawn_sync(db: &std::path::Path) {
    use std::os::unix::process::CommandExt;
    let Ok(exe) = std::env::current_exe() else { return };
    let state = state_dir(db);
    let _ = std::fs::create_dir_all(&state);
    let log = std::fs::OpenOptions::new().create(true).append(true).open(state.join("sync.log"));
    let (out, err) = match log.and_then(|f| Ok((f.try_clone()?, f))) {
        Ok((a, b)) => (std::process::Stdio::from(a), std::process::Stdio::from(b)),
        Err(_) => (std::process::Stdio::null(), std::process::Stdio::null()),
    };
    let _ = std::process::Command::new(exe)
        .args(["sync", "--if-stale", "10", "--quiet-minutes", "20", "--background", "--db"])
        .arg(db)
        .stdin(std::process::Stdio::null())
        .stdout(out)
        .stderr(err)
        .process_group(0)
        .spawn();
}

/// `lore hook session-start`: print the digest of earlier sessions in this repo (stdout
/// becomes context the model sees), then start a background sync. Any problem prints nothing
/// and exits 0: a hook must never slow or break startup.
fn hook(argv: &[String]) -> i32 {
    if argv.first().map(String::as_str) != Some("session-start") {
        return 0;
    }
    let db = default_db_path();
    let mut input = String::new();
    let _ = std::io::stdin().read_to_string(&mut input);
    let v: Value = serde_json::from_str(&input).unwrap_or(Value::Null);
    let cwd = v.get("cwd").and_then(Value::as_str).unwrap_or("");
    let sid = v.get("session_id").and_then(Value::as_str).unwrap_or("");
    let recent = std::env::var("LORE_DIGEST_RECENT").ok().and_then(|x| x.parse().ok()).unwrap_or(5);
    if db.exists() && !cwd.is_empty() {
        if let Ok(store) = retrieval::Store::open_lite(&db) {
            let text = tools::digest(&store, cwd, sid, recent);
            if !text.is_empty() {
                println!("{text}");
                if !state_dir(&db).join("summaries.enabled").exists() {
                    println!("(Session summaries are off. `lore summarize --enable` turns them on: they send transcripts to Haiku and use your plan.)");
                }
            }
        }
    }
    spawn_sync(&db);
    0
}

/// `lore purge [--yes]`: delete the store, its backup and lore's state. Transcripts in
/// ~/.claude, the binary and the model are left alone.
fn purge(argv: &[String]) -> i32 {
    let db = default_db_path();
    let mut targets: Vec<PathBuf> = ["", "-wal", "-shm", ".pre-migrate"].iter().map(|s| PathBuf::from(format!("{}{s}", db.display()))).collect();
    targets.extend([db.with_extension("sync.lock"), db.with_extension("summarize.lock"), state_dir(&db)]);
    let targets: Vec<PathBuf> = targets.into_iter().filter(|p| p.exists()).collect();
    if targets.is_empty() {
        println!("nothing to delete");
        return 0;
    }
    if !argv.iter().any(|a| a == "--yes") {
        println!("lore purge would delete:");
        for t in &targets { println!("  {}", t.display()); }
        println!("Run `lore purge --yes` to delete them. Transcripts in ~/.claude are not touched.");
        return 0;
    }
    let mut rc = 0;
    for t in &targets {
        let r = if t.is_dir() { std::fs::remove_dir_all(t) } else { std::fs::remove_file(t) };
        if let Err(e) = r { eprintln!("lore purge: {}: {e}", t.display()); rc = 1; }
    }
    if rc == 0 { println!("deleted {} item(s)", targets.len()); }
    rc
}

/// `lore migrate`: back up the store, re-embed every chunk with the in-process model, then
/// VACUUM. Resumable: an interrupted run leaves committed batches and picks up the rest.
fn migrate(argv: &[String]) -> i32 {
    let mut db = default_db_path();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--db" => { db = expand(PathBuf::from(argv.get(i + 1).cloned().unwrap_or_default())); i += 1; }
            other => { eprintln!("lore migrate: unknown argument {other}"); return 2; }
        }
        i += 1;
    }
    let lock = match std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(db.with_extension("sync.lock")) {
        Ok(f) => f,
        Err(e) => { eprintln!("lore migrate: cannot open lock: {e}"); return 1; }
    };
    if let Err(e) = lock.lock() { eprintln!("lore migrate: {e}"); return 1; }
    let w = match store::Writer::open(&db) { Ok(w) => w, Err(e) => { eprintln!("lore migrate: {e}"); return 1; } };
    let backup = db.with_extension("db.pre-migrate");
    if !backup.exists() {
        println!("backing up to {}", backup.display());
        if let Err(e) = w.db.execute("VACUUM INTO ?", [backup.to_string_lossy()]) { eprintln!("lore migrate: backup failed: {e}"); return 1; }
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&backup, std::fs::Permissions::from_mode(0o400));
    } else {
        println!("backup already at {}; keeping it", backup.display());
    }
    let t0 = std::time::Instant::now();
    let mut last = 0;
    let r = embed::embed_store_with(&w, 0, &mut |done, pending| {
        if done == pending || done - last >= pending / 50 + 1 {
            last = done;
            let rate = done as f64 / t0.elapsed().as_secs_f64().max(0.001);
            println!("embedded {done}/{pending} ({rate:.0}/s, ~{:.0} min left)", (pending - done) as f64 / rate.max(0.001) / 60.0);
        }
    });
    match r {
        Ok((pending, done)) => println!("embed: model={} pending={pending} embedded={done}", embed::MODEL),
        Err(e) => { eprintln!("lore migrate: {e}"); return 1; }
    }
    println!("compacting");
    if let Err(e) = w.db.execute_batch("VACUUM") { eprintln!("lore migrate: vacuum failed: {e}"); return 1; }
    println!("done in {:.0} s; the old store is kept read-only at {}", t0.elapsed().as_secs_f64(), backup.display());
    0
}

/// `lore forget <session-id | repo:name>`: remove sessions and everything derived from them,
/// and keep them out of future syncs.
fn forget_cmd(argv: &[String]) -> i32 {
    let mut db = default_db_path();
    let mut target = None;
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--db" => { db = expand(PathBuf::from(argv.get(i + 1).cloned().unwrap_or_default())); i += 1; }
            t if target.is_none() && !t.starts_with("--") => target = Some(t.to_string()),
            other => { eprintln!("lore forget: unknown argument {other}"); return 2; }
        }
        i += 1;
    }
    let Some(target) = target else { eprintln!("usage: lore forget <session-id | repo:name> [--db PATH]"); return 2; };
    let lock = match std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(db.with_extension("sync.lock")) {
        Ok(f) => f,
        Err(e) => { eprintln!("lore forget: cannot open lock: {e}"); return 1; }
    };
    if let Err(e) = lock.lock() { eprintln!("lore forget: {e}"); return 1; }
    let w = match store::Writer::open(&db) { Ok(w) => w, Err(e) => { eprintln!("lore forget: {e}"); return 1; } };
    match forget::forget(&w, &state_dir(&db), &notes_dir(&db), &target) {
        Ok(r) => {
            println!("forgot {} session(s): {} findings, {} documents, {} chunks, {} summary note(s) deleted", r.sessions, r.findings, r.documents, r.chunks, r.notes_deleted);
            for n in &r.notes_kept {
                println!("  kept a note outside lore's notes directory; delete it yourself if you want it gone: {n}");
            }
            println!("Transcripts in ~/.claude are untouched; future syncs skip these sessions.");
            0
        }
        Err(e) => { eprintln!("lore forget: {e}"); 1 }
    }
}

/// `lore summarize`: summarise idle sessions with a clean `claude -p`. Off until `--enable`.
fn summarize(argv: &[String]) -> i32 {
    let mut db = default_db_path();
    let mut notes: Option<PathBuf> = std::env::var_os("LORE_NOTES_DIR").filter(|v| !v.is_empty()).map(|p| expand(PathBuf::from(p)));
    let (mut batch, mut model, mut timeout, mut budget, mut cap, mut only) = (5usize, "haiku".to_string(), 180u64, 600u64, 40i64, None);
    let mut action = "run";
    let mut i = 0;
    let val = |i: usize| argv.get(i + 1).cloned().unwrap_or_default();
    while i < argv.len() {
        match argv[i].as_str() {
            "--enable" => action = "enable",
            "--disable" => action = "disable",
            "--status" => action = "status",
            "--db" => { db = expand(PathBuf::from(val(i))); i += 1; }
            "--notes-dir" => { notes = Some(expand(PathBuf::from(val(i)))); i += 1; }
            "--batch" => { batch = val(i).parse().unwrap_or(5); i += 1; }
            "--model" => { model = val(i); i += 1; }
            "--timeout" => { timeout = val(i).parse().unwrap_or(180); i += 1; }
            "--budget" => { budget = val(i).parse().unwrap_or(600); i += 1; }
            "--daily-cap" => { cap = val(i).parse().unwrap_or(40); i += 1; }
            "--session" => { only = Some(val(i)); i += 1; }
            other => { eprintln!("lore summarize: unknown argument {other}"); return 2; }
        }
        i += 1;
    }
    let state = state_dir(&db);
    let marker = state.join("summaries.enabled");
    match action {
        "enable" => {
            let _ = std::fs::create_dir_all(&state);
            return match std::fs::write(&marker, "") {
                Ok(_) => { println!("summaries on: idle sessions are sent to `claude -p --model {model}` (your plan, no tools) and their findings stored locally"); 0 }
                Err(e) => { eprintln!("lore summarize: {e}"); 1 }
            };
        }
        "disable" => { let _ = std::fs::remove_file(&marker); println!("summaries off"); return 0; }
        "status" => { println!("summaries {}", if marker.exists() { "on" } else { "off (turn on with `lore summarize --enable`)" }); return 0; }
        _ => {}
    }
    if !marker.exists() && only.is_none() {
        println!("summarize: off; nothing sent. Turn on with `lore summarize --enable`.");
        return 0;
    }
    let lock = match std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(db.with_extension("summarize.lock")) {
        Ok(f) => f,
        Err(e) => { eprintln!("lore summarize: cannot open lock: {e}"); return 1; }
    };
    if lock.try_lock().is_err() {
        println!("summarize: another summariser is running; skipped");
        return 0;
    }
    let w = match store::Writer::open(&db) {
        Ok(w) => w,
        Err(e) => { eprintln!("lore summarize: cannot open {}: {e}", db.display()); return 1; }
    };
    let o = summaries::RunOptions {
        notes_dir: notes.unwrap_or_else(|| notes_dir(&db)),
        state_dir: state,
        model,
        batch,
        timeout: std::time::Duration::from_secs(timeout),
        budget: std::time::Duration::from_secs(budget),
        daily_cap: cap,
        only,
    };
    match summaries::run(&w, &o) {
        Ok(c) => {
            if c[2].1 > 0 {
                let _ = embed::embed_store(&w, 2000);
            }
            println!("summarize: {}", c.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" "));
            c[5].1 as i32
        }
        Err(e) => { eprintln!("lore summarize: {e}"); 78 }
    }
}

/// Hooks for the parity harness: `render` and `ingest-summaries`, both reading JSON on stdin.
fn golden(argv: &[String]) -> i32 {
    let mut input = String::new();
    let _ = std::io::Read::read_to_string(&mut std::io::stdin(), &mut input);
    let items: Vec<Value> = serde_json::from_str(&input).unwrap_or_default();
    match argv.first().map(String::as_str) {
        Some("render") => {
            let out: Vec<Value> = items.iter().map(|it| {
                let fm: Vec<String> = it["frontmatter"].as_array().map(|a| a.iter().map(py::str_).collect()).unwrap_or_default();
                let data = it["data"].as_object().cloned().unwrap_or_default();
                Value::String(summaries::render_note(&fm, it["title"].as_str().unwrap_or(""), &data))
            }).collect();
            println!("{}", Value::Array(out));
            0
        }
        Some("claude-result") => {
            let out: Vec<Value> = items.iter().map(|env| match summaries::claude_result(env) {
                summaries::Outcome::Data(d) => serde_json::json!([Value::Object(d), "", ""]),
                summaries::Outcome::Auth(m) => serde_json::json!([null, "auth", m]),
                summaries::Outcome::Unavailable(m) => serde_json::json!([null, "unavailable", m]),
                summaries::Outcome::Error(m) => serde_json::json!([null, "error", m]),
            }).collect();
            println!("{}", Value::Array(out));
            0
        }
        Some("ingest-summaries") => {
            let w = match store::Writer::open(std::path::Path::new(argv.get(1).map(String::as_str).unwrap_or(""))) { Ok(w) => w, Err(e) => { eprintln!("{e}"); return 1; } };
            let (mut ok, mut failed) = (0, 0);
            for it in &items {
                let side = &it["side"];
                let g = |k: &str| side.get(k).filter(|v| py::truthy(v)).map(py::str_).unwrap_or_default();
                let s = summaries::Side {
                    title: g("title"), date: g("date"), repo: side.get("repo").cloned().unwrap_or(Value::Null),
                    source_hash: g("source_hash"), source_chars: side.get("source_chars").and_then(Value::as_i64).unwrap_or(0),
                    entities: side.get("entities").and_then(Value::as_array).map(|a| a.iter().map(py::str_).collect()).unwrap_or_default(),
                };
                let sid = it["sid"].as_str().unwrap_or("");
                let _ = w.db.execute_batch("BEGIN");
                match summaries::ingest_summary(&w, sid, std::path::Path::new(it["note"].as_str().unwrap_or("")), &s) {
                    Ok(_) => { let _ = w.db.execute_batch("COMMIT"); ok += 1; }
                    Err(e) => { let _ = w.db.execute_batch("ROLLBACK"); failed += 1; println!("failed {sid}: {e}"); }
                }
            }
            println!("ingested={ok} failed={failed}");
            0
        }
        _ => 2,
    }
}

/// `lore stats`: the same report as the `knowledge_stats` tool.
fn stats_cmd(argv: &[String]) -> i32 {
    let (mut db, mut days) = (default_db_path(), stats::DEFAULT_DAYS);
    let mut i = 0;
    while i < argv.len() {
        let val = argv.get(i + 1).cloned().unwrap_or_default();
        match argv[i].as_str() {
            "--db" => db = expand(PathBuf::from(val)),
            "--days" => match val.parse() { Ok(n) => days = n, Err(_) => { eprintln!("lore stats: bad --days {val}"); return 2; } },
            other => { eprintln!("lore stats: unknown argument {other}"); return 2; }
        }
        i += 2;
    }
    let store = match retrieval::Store::open_lite(&db) {
        Ok(s) => s,
        Err(e) => { eprintln!("lore stats: cannot open {}: {e}", db.display()); return 1; }
    };
    match stats::stats(&store, &usage_log_path(), days) {
        Ok(t) => { println!("{t}"); 0 }
        Err(e) => { eprintln!("lore stats: {e}"); 1 }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("mcp") => mcp(args.get(1).map(|p| expand(PathBuf::from(p))).unwrap_or_else(default_db_path)),
        Some("sync") => sync(&args[1..]),
        Some("summarize") => summarize(&args[1..]),
        Some("stats") => stats_cmd(&args[1..]),
        Some("forget") => forget_cmd(&args[1..]),
        Some("migrate") => migrate(&args[1..]),
        Some("hook") => hook(&args[1..]),
        Some("purge") => purge(&args[1..]),
        Some("base") if args.get(1).map(String::as_str) == Some("build") => base_build(&args[2..]),
        Some("_golden") => golden(&args[1..]),
        Some("--version") => {
            println!("lore {}", env!("CARGO_PKG_VERSION"));
            0
        }
        _ => {
            eprintln!("usage: lore mcp [path-to-knowledge.db]\n       lore sync [--db PATH] [--projects-dir DIR] [--paths FILE...] [--since YYYY-MM-DD] [--quiet-minutes N] [--force] [--limit N] [--no-subagents] [--verbose] [--wait] [--embed-limit N | --no-embed] [--retain-days N] [--if-stale MIN] [--background]\n       lore stats [--days N] [--db PATH]\n       lore forget <session-id | repo:name> [--db PATH]\n       lore migrate [--db PATH]\n       lore hook session-start   (reads the hook JSON on stdin)\n       lore purge [--yes]\n       lore base build [--steps repos,tf,ingest(-repos|-tf),readmes] [--db PATH] [--out DIR] [--org tkww] [--topic T] [--seed FILE] [--tf-seed FILE] [--tf-repos FILE] [--state DIR] [--tree-ttl 7] [--jobs 10] [--readme-limit N]\n       lore summarize [--enable | --disable | --status] [--db PATH] [--notes-dir DIR] [--batch 5] [--model haiku] [--timeout 180] [--budget 600] [--daily-cap 40] [--session ID]");
            2
        }
    };
    std::process::exit(code);
}
