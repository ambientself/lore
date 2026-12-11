//! Forgetting and retention. Claude Code deletes transcripts after `cleanupPeriodDays`, but the
//! store would keep them forever, so the user needs a way to remove a session (or every session
//! in a repo) and everything derived from it, and an age limit. A forgotten session is recorded
//! in a tombstone list so the next sync does not re-ingest it from a transcript still on disk.

use crate::store::Writer;
use rusqlite::params;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub struct Tombstones {
    path: PathBuf,
    pub keys: BTreeSet<String>,
}

impl Tombstones {
    pub fn load(state_dir: &Path) -> Self {
        let path = state_dir.join("forgotten.json");
        let keys = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok())
            .map(|v| v.into_iter().collect())
            .unwrap_or_default();
        Tombstones { path, keys }
    }
    /// True for a forgotten session and for any subagent transcript under one.
    pub fn covers(&self, key: &str) -> bool {
        self.keys.contains(key) || key.split_once('/').is_some_and(|(parent, _)| self.keys.contains(parent))
    }
    fn save(&self) -> std::io::Result<()> {
        if let Some(d) = self.path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = self.path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&self.keys)?)?;
        std::fs::rename(tmp, &self.path)
    }
}

#[derive(Default)]
pub struct Removed {
    pub sessions: usize,
    pub findings: usize,
    pub documents: usize,
    pub chunks: usize,
    pub notes_deleted: usize,
    pub notes_kept: Vec<String>,
}

fn delete_document(w: &Writer, doc_id: &str, r: &mut Removed) -> rusqlite::Result<()> {
    w.db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT rowid FROM chunks WHERE document_id = ?)", [doc_id])?;
    r.chunks += w.db.execute("DELETE FROM chunks WHERE document_id = ?", [doc_id])?;
    r.documents += w.db.execute("DELETE FROM documents WHERE id = ?", [doc_id])?;
    Ok(())
}

/// Removes sessions by entity key (`<id>` or `<parent>/<agent>`), with their transcripts,
/// summaries, findings and edges. A summary note is deleted only if it sits under `notes_dir`.
fn delete_sessions(w: &Writer, keys: &[String], notes_dir: &Path) -> rusqlite::Result<Removed> {
    let mut r = Removed::default();
    w.db.execute_batch("BEGIN")?;
    let res = (|| -> rusqlite::Result<()> {
        for key in keys {
            let eid = format!("session:{key}");
            let attrs: Option<String> = w.db.query_row("SELECT attrs FROM entities WHERE id = ?", [&eid], |x| x.get(0)).ok();
            let findings: Vec<String> = {
                let mut st = w.db.prepare("SELECT id FROM entities WHERE kind = 'finding' AND json_extract(attrs, '$.session') = ?")?;
                let v = st.query_map([key], |x| x.get(0))?.collect::<rusqlite::Result<_>>()?;
                v
            };
            for f in &findings {
                w.db.execute("DELETE FROM relations WHERE src_id = ?1 OR dst_id = ?1", [f])?;
                w.db.execute("DELETE FROM entities WHERE id = ?", [f])?;
            }
            r.findings += findings.len();
            delete_document(w, &format!("session-transcript:{key}"), &mut r)?;
            delete_document(w, &format!("session-summary:{key}"), &mut r)?;
            w.db.execute("DELETE FROM relations WHERE src_id = ?1 OR dst_id = ?1", [&eid])?;
            r.sessions += w.db.execute("DELETE FROM entities WHERE id = ?", [&eid])?;
            let note = attrs
                .and_then(|a| serde_json::from_str::<Value>(&a).ok())
                .and_then(|a| a.get("summary_path").and_then(Value::as_str).map(PathBuf::from));
            if let Some(n) = note {
                if n.starts_with(notes_dir) {
                    if std::fs::remove_file(&n).is_ok() {
                        r.notes_deleted += 1;
                    }
                } else if n.exists() {
                    r.notes_kept.push(n.display().to_string());
                }
            }
        }
        // Jira issues exist only because a session mentioned them; drop the ones left unreferenced.
        w.db.execute(
            "DELETE FROM entities WHERE kind = 'jira_issue' AND source_id = 'claude-sessions' \
             AND NOT EXISTS (SELECT 1 FROM relations WHERE src_id = entities.id OR dst_id = entities.id)",
            params![],
        )?;
        Ok(())
    })();
    match res {
        Ok(()) => w.db.execute_batch("COMMIT")?,
        Err(e) => {
            let _ = w.db.execute_batch("ROLLBACK");
            return Err(e);
        }
    }
    Ok(r)
}

/// Session keys a target names: a session id (or unique prefix of 8+ characters), or every
/// session in a repo (`repo:<key>` or the bare repo key). Subagent sessions come along.
pub fn resolve(w: &Writer, target: &str) -> rusqlite::Result<Vec<String>> {
    let mut tops: Vec<String> = Vec::new();
    let repo = target.strip_prefix("repo:").unwrap_or(target);
    let mut st = w.db.prepare(
        "SELECT e.key FROM entities e JOIN relations r ON r.src_id = e.id AND r.rel_type = 'in_repo' \
         WHERE e.kind = 'session' AND r.dst_id = ? AND json_extract(e.attrs, '$.parent_session') IS NULL",
    )?;
    tops.extend(st.query_map([format!("repo:{repo}")], |x| x.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?);
    if tops.is_empty() && !target.starts_with("repo:") && target.len() >= 8 {
        let mut st = w.db.prepare("SELECT key FROM entities WHERE kind = 'session' AND key LIKE ? || '%' AND key NOT LIKE '%/%'")?;
        let m: Vec<String> = st.query_map([target], |x| x.get(0))?.collect::<rusqlite::Result<_>>()?;
        if m.len() == 1 {
            tops = m;
        }
    }
    let mut all = tops.clone();
    let mut st = w.db.prepare("SELECT key FROM entities WHERE kind = 'session' AND key LIKE ? || '/%'")?;
    for t in &tops {
        all.extend(st.query_map([t], |x| x.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?);
    }
    Ok(all)
}

pub fn forget(w: &Writer, state_dir: &Path, notes_dir: &Path, target: &str) -> Result<Removed, String> {
    let keys = resolve(w, target).map_err(|e| e.to_string())?;
    if keys.is_empty() {
        return Err(format!("no session or repo matches {target}"));
    }
    let mut t = Tombstones::load(state_dir);
    t.keys.extend(keys.iter().filter(|k| !k.contains('/')).cloned());
    t.save().map_err(|e| format!("cannot record the tombstones: {e}"))?;
    delete_sessions(w, &keys, notes_dir).map_err(|e| e.to_string())
}

/// Removes sessions whose transcript was last written before `cutoff` (epoch seconds), the same
/// clock Claude Code's own cleanup and sync's skip use, so a pruned session is never re-ingested.
pub fn prune(w: &Writer, notes_dir: &Path, cutoff: i64) -> Result<Removed, String> {
    let keys: Vec<String> = (|| {
        let mut st = w.db.prepare(
            "SELECT key FROM entities WHERE kind = 'session' AND source_id = 'claude-sessions' \
             AND json_extract(attrs, '$.transcript_mtime') < ?",
        )?;
        let v = st.query_map([cutoff], |x| x.get(0))?.collect::<rusqlite::Result<_>>();
        v
    })()
    .map_err(|e: rusqlite::Error| e.to_string())?;
    if keys.is_empty() {
        return Ok(Removed::default());
    }
    delete_sessions(w, &keys, notes_dir).map_err(|e| e.to_string())
}
