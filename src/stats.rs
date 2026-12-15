//! `knowledge_stats` and `lore stats`: how much lore is used and how big the store is.
//! Reads `calls.jsonl` and the store; writes nothing. Never prints logged arguments, because
//! searches and SQL can hold private text.

use crate::py;
use crate::retrieval::Store;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_DAYS: i64 = 30;
const TOP_OBJECTS: usize = 8;

#[derive(Default)]
struct Tool {
    ok: usize,
    empty: usize,
    error: usize,
    ms: Vec<f64>,
}

/// The usage section. `since` is an ISO time (UTC); `None` for `log` means there is no log.
fn usage(log: Option<&str>, since: &str, days: i64) -> String {
    let mut tools: BTreeMap<String, Tool> = BTreeMap::new();
    let mut per_day: BTreeMap<String, usize> = BTreeMap::new();
    let (mut first, mut all, mut skipped) = (String::new(), 0, 0);
    for line in log.unwrap_or("").lines().filter(|l| !l.trim().is_empty()) {
        let rec: Value = serde_json::from_str(line).unwrap_or(Value::Null);
        let (Some(ts), Some(tool)) = (rec["ts"].as_str(), rec["tool"].as_str()) else {
            skipped += 1;
            continue;
        };
        all += 1;
        if first.is_empty() || ts < first.as_str() {
            first = ts.to_string();
        }
        if ts < since {
            continue;
        }
        *per_day.entry(py::take(ts, 10)).or_default() += 1;
        let t = tools.entry(tool.to_string()).or_default();
        match rec["outcome"].as_str() {
            Some("ok") => t.ok += 1,
            Some("empty") => t.empty += 1,
            _ => t.error += 1,
        }
        t.ms.extend(rec["ms"].as_f64());
    }
    let mut out = vec![format!("usage, last {days} day(s), UTC:")];
    if all == 0 {
        out.push("  no calls logged yet".into());
    } else {
        out.push(format!("  calls: {}  (all time: {all}, logged since {})", per_day.values().sum::<usize>(), py::take(&first, 10)));
    }
    if skipped > 0 {
        out.push(format!("  unreadable log lines skipped: {skipped}"));
    }
    if !tools.is_empty() {
        out.push(format!("\n  {:<20} {:>6} {:>6} {:>6} {:>6} {:>9} {:>9}", "tool", "calls", "ok", "empty", "error", "p50 ms", "max ms"));
        let mut rows: Vec<_> = tools.into_iter().collect();
        rows.sort_by_key(|(_, t)| std::cmp::Reverse(t.ok + t.empty + t.error));
        for (name, mut t) in rows {
            t.ms.sort_by(f64::total_cmp);
            let at = |i: usize| t.ms.get(i).map_or("-".into(), |v| format!("{v:.1}"));
            let last = t.ms.len().saturating_sub(1);
            out.push(format!("  {name:<20} {:>6} {:>6} {:>6} {:>6} {:>9} {:>9}", t.ok + t.empty + t.error, t.ok, t.empty, t.error, at(last / 2), at(last)));
        }
        out.push("\n  calls per day (days with none are left out):".into());
        out.extend(per_day.iter().map(|(d, n)| format!("    {d} {n:>6}")));
    }
    out.join("\n")
}

fn mb(bytes: i64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

fn storage(store: &Store, db: &Path) -> rusqlite::Result<String> {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len() as i64);
    let mut wal = db.as_os_str().to_owned();
    wal.push("-wal");
    let pragma = |name: &str| store.db.query_row(&format!("PRAGMA {name}"), [], |r| r.get::<_, i64>(0));
    let (pages, free) = (pragma("page_count")?, pragma("freelist_count")?);
    let mut out = vec![
        "storage:".to_string(),
        format!("  {:<28} {:>10}", "knowledge.db", mb(size(db))),
        format!("  {:<28} {:>10}", "write-ahead log (-wal)", mb(size(Path::new(&wal)))),
        format!("  free pages: {free} of {pages} ({} a VACUUM could reclaim)", mb(free * pragma("page_size")?)),
        "\n  largest tables and indexes:".into(),
    ];
    let mut st = store.db.prepare("SELECT name, SUM(pgsize) n FROM dbstat WHERE aggregate = TRUE GROUP BY name ORDER BY n DESC LIMIT ?1")?;
    for r in st.query_map([TOP_OBJECTS], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))? {
        let (name, n) = r?;
        out.push(format!("    {name:<26} {:>10}", mb(n)));
    }
    Ok(out.join("\n"))
}

fn content(store: &Store, db: &Path) -> rusqlite::Result<String> {
    let (sessions, findings, oldest, newest): (i64, i64, Option<String>, Option<String>) = store.db.query_row(
        "SELECT COUNT(*) FILTER (WHERE kind = 'session'), COUNT(*) FILTER (WHERE kind = 'finding'), \
         MIN(json_extract(attrs, '$.started_at')) FILTER (WHERE kind = 'session'), \
         MAX(json_extract(attrs, '$.started_at')) FILTER (WHERE kind = 'session') \
         FROM entities WHERE kind IN ('session', 'finding')",
        [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
    let (chunks, embedded): (i64, i64) = store.db.query_row("SELECT COUNT(*), COUNT(embedding) FROM chunks", [], |r| Ok((r.get(0)?, r.get(1)?)))?;
    let or_unknown = |s: Option<String>| s.filter(|s| !s.is_empty()).unwrap_or_else(|| "unknown".into());
    let stamp = std::fs::read_to_string(crate::state_dir(db).join("sync.stamp")).ok().map(|s| s.trim().to_string());
    Ok([
        "content:".to_string(),
        format!("  sessions (with subagents): {sessions}"),
        format!("  findings: {findings}"),
        format!("  chunks: {chunks}  embedded: {embedded}"),
        format!("  oldest session started: {}", or_unknown(oldest)),
        format!("  newest session started: {}", or_unknown(newest)),
        format!("  last sync started: {}", or_unknown(stamp)),
    ].join("\n"))
}

pub fn stats(store: &Store, log: &Path, days: i64) -> Result<String, String> {
    let days = days.clamp(1, 3650);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let text = std::fs::read(log).ok().map(|b| String::from_utf8_lossy(&b).into_owned());
    let db = store.db.path().unwrap_or_default().to_string();
    let parts = [
        usage(text.as_deref(), &py::iso_from_epoch(now - days * 86400), days),
        storage(store, Path::new(&db)).map_err(|e| e.to_string())?,
        content(store, Path::new(&db)).map_err(|e| e.to_string())?,
    ];
    Ok(parts.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = concat!(
        r#"{"ts":"2026-01-01T00:00:00+00:00","tool":"knowledge_sql","args":{"sql":"SECRET"},"outcome":"ok","ms":9.0}"#, "\n",
        r#"{"ts":"2026-02-01T10:00:00+00:00","tool":"knowledge_search","args":{"query":"SECRET"},"outcome":"ok","ms":10.0}"#, "\n",
        "not json SECRET\n",
        r#"{"ts":"2026-02-01T11:00:00+00:00","tool":"knowledge_search","args":{"query":"SECRET"},"outcome":"empty","ms":30.0}"#, "\n",
        r#"{"ts":"2026-02-02T11:00:00+00:00","tool":"knowledge_search","args":{},"outcome":"error","ms":20.0}"#, "\n",
        r#"{"tool":"knowledge_sql"}"#, "\n",
    );

    #[test]
    fn usage_counts_the_window_and_skips_bad_lines() {
        let out = usage(Some(LOG), "2026-01-15T00:00:00+00:00", 30);
        assert!(out.contains("calls: 3  (all time: 4, logged since 2026-01-01)"), "{out}");
        assert!(out.contains("unreadable log lines skipped: 2"), "{out}");
        let row: Vec<&str> = out.lines().find(|l| l.contains("knowledge_search")).unwrap().split_whitespace().collect();
        assert_eq!(row, ["knowledge_search", "3", "1", "1", "1", "20.0", "30.0"]);
        assert!(!out.contains("knowledge_sql"), "{out}");
        assert!(out.contains("2026-02-01      2"), "{out}");
    }

    #[test]
    fn usage_never_prints_arguments() {
        assert!(!usage(Some(LOG), "2000-01-01T00:00:00+00:00", 3650).contains("SECRET"));
    }

    #[test]
    fn a_missing_or_empty_log_is_not_an_error() {
        for log in [None, Some(""), Some("\n")] {
            assert!(usage(log, "2026-01-01T00:00:00+00:00", 30).contains("no calls logged yet"));
        }
    }

    #[test]
    fn stats_works_on_a_new_empty_store() {
        let dir = std::env::temp_dir().join(format!("lore-stats-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("knowledge.db");
        drop(crate::store::Writer::open(&db).unwrap());
        let out = stats(&Store::open_lite(&db).unwrap(), &dir.join("none.jsonl"), DEFAULT_DAYS);
        std::fs::remove_dir_all(&dir).unwrap();
        let out = out.unwrap();
        assert!(out.contains("no calls logged yet") && out.contains("sessions (with subagents): 0") && out.contains("largest tables"), "{out}");
    }
}
