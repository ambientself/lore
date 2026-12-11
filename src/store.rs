//! The write side of the store: schema, entity and relation upserts, documents and chunks.
//! A port of kb/store.py, kb/documents.py and kb/chunker.py with the same ids and rules.

use crate::py;
use regex::Regex;
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

pub const TRUST_MECHANICAL: &str = "mechanical";
pub const TRUST_CURATED: &str = "curated";
pub const TRUST_UNTRUSTED: &str = "crawled-untrusted";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS sources (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,
    uri           TEXT,
    generated_at  TEXT,
    ingested_at   TEXT NOT NULL,
    row_count     INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS entities (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    key         TEXT NOT NULL,
    name        TEXT,
    attrs       TEXT NOT NULL DEFAULT '{}',
    source_id   TEXT REFERENCES sources(id),
    trust       TEXT NOT NULL DEFAULT 'mechanical',
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,
    UNIQUE (kind, key)
);
CREATE INDEX IF NOT EXISTS idx_entities_kind ON entities(kind);
CREATE INDEX IF NOT EXISTS idx_entities_source ON entities(source_id);
CREATE TABLE IF NOT EXISTS relations (
    id          TEXT PRIMARY KEY,
    src_id      TEXT NOT NULL REFERENCES entities(id),
    dst_id      TEXT NOT NULL REFERENCES entities(id),
    rel_type    TEXT NOT NULL,
    attrs       TEXT NOT NULL DEFAULT '{}',
    source_id   TEXT REFERENCES sources(id),
    provenance  TEXT NOT NULL DEFAULT 'mechanical',
    last_seen   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_relations_src ON relations(src_id);
CREATE INDEX IF NOT EXISTS idx_relations_dst ON relations(dst_id);
CREATE INDEX IF NOT EXISTS idx_relations_type ON relations(rel_type);
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    entity_id   TEXT REFERENCES entities(id),
    title       TEXT,
    uri         TEXT,
    body        TEXT NOT NULL,
    body_hash   TEXT NOT NULL,
    trust       TEXT NOT NULL DEFAULT 'mechanical',
    source_id   TEXT REFERENCES sources(id),
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id            TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL REFERENCES documents(id),
    entity_id     TEXT REFERENCES entities(id),
    ordinal       INTEGER NOT NULL,
    heading_path  TEXT,
    line_start    INTEGER,
    line_end      INTEGER,
    content       TEXT NOT NULL,
    embedding     BLOB,
    embedding_sig TEXT,
    trust         TEXT NOT NULL DEFAULT 'mechanical',
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_entity ON chunks(entity_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    heading_path, content, content=chunks, content_rowid=rowid
);
";

pub fn now() -> String {
    py::utc_now_iso()
}

pub fn sha256_hex(s: &str) -> String {
    Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn relation_id(src: &str, dst: &str, rel_type: &str, discriminator: &str) -> String {
    sha256_hex(&format!("{src}\0{dst}\0{rel_type}\0{discriminator}"))[..32].to_string()
}

pub struct Writer {
    pub db: Connection,
}

impl Writer {
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let db = Connection::open(path)?;
        db.busy_timeout(Duration::from_secs(5))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.pragma_update(None, "foreign_keys", "ON")?;
        db.execute_batch(SCHEMA)?;
        Ok(Writer { db })
    }

    pub fn exists(&self, eid: &str) -> rusqlite::Result<bool> {
        Ok(self.db.prepare_cached("SELECT 1 FROM entities WHERE id = ?")?.query_row([eid], |_| Ok(())).optional()?.is_some())
    }

    pub fn register_source(&self, id: &str, kind: &str, uri: &str, generated_at: &str, row_count: i64) -> rusqlite::Result<()> {
        self.db.execute(
            "INSERT INTO sources (id, kind, uri, generated_at, ingested_at, row_count) \
             VALUES (?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, uri=excluded.uri, \
             generated_at=excluded.generated_at, ingested_at=excluded.ingested_at, \
             row_count=excluded.row_count",
            (id, kind, uri, generated_at, now(), row_count),
        )?;
        Ok(())
    }

    /// Curated wins; attrs merge key-wise with the new writer winning per key.
    pub fn upsert_entity(&self, kind: &str, key: &str, name: &str, attrs: &Map<String, Value>, source_id: &str, trust: &str) -> rusqlite::Result<String> {
        let eid = format!("{kind}:{key}");
        let stamp = now();
        let existing: Option<(Option<String>, Option<String>, String)> = self
            .db
            .prepare_cached("SELECT attrs, name, trust FROM entities WHERE id = ?")?
            .query_row([&eid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .optional()?;
        let Some((old_attrs, old_name, old_trust)) = existing else {
            self.db.prepare_cached(
                "INSERT INTO entities (id, kind, key, name, attrs, source_id, trust, first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            )?.execute((&eid, kind, key, if name.is_empty() { key } else { name }, py::json_dumps(&Value::Object(attrs.clone())), source_id, trust, &stamp, &stamp))?;
            return Ok(eid);
        };
        if old_trust == TRUST_CURATED {
            self.db.prepare_cached("UPDATE entities SET last_seen = ? WHERE id = ?")?.execute((&stamp, &eid))?;
            return Ok(eid);
        }
        let mut merged = match old_attrs.as_deref().map(serde_json::from_str::<Value>) {
            Some(Ok(Value::Object(m))) => m,
            _ => Map::new(),
        };
        for (k, v) in attrs {
            merged.insert(k.clone(), v.clone());
        }
        let name = if !name.is_empty() { name.to_string() } else { old_name.filter(|n| !n.is_empty()).unwrap_or_else(|| key.to_string()) };
        self.db.prepare_cached("UPDATE entities SET name = ?, attrs = ?, source_id = ?, trust = ?, last_seen = ? WHERE id = ?")?
            .execute((name, py::json_dumps(&Value::Object(merged)), source_id, trust, &stamp, &eid))?;
        Ok(eid)
    }

    pub fn upsert_relation(&self, src: &str, dst: &str, rel_type: &str, attrs: &Value, source_id: &str) -> rusqlite::Result<String> {
        self.upsert_relation_p(src, dst, rel_type, attrs, source_id, TRUST_MECHANICAL)
    }

    pub fn upsert_relation_p(&self, src: &str, dst: &str, rel_type: &str, attrs: &Value, source_id: &str, provenance: &str) -> rusqlite::Result<String> {
        self.upsert_relation_d(src, dst, rel_type, attrs, source_id, provenance, "")
    }

    /// With a discriminator, so one (src, dst, type) can carry several edges (one per declaration site).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_relation_d(&self, src: &str, dst: &str, rel_type: &str, attrs: &Value, source_id: &str, provenance: &str, discriminator: &str) -> rusqlite::Result<String> {
        let rid = relation_id(src, dst, rel_type, discriminator);
        self.db.prepare_cached(
            "INSERT INTO relations (id, src_id, dst_id, rel_type, attrs, source_id, provenance, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET attrs=excluded.attrs, source_id=excluded.source_id, last_seen=excluded.last_seen",
        )?.execute((&rid, src, dst, rel_type, py::json_dumps(attrs), source_id, provenance, now()))?;
        Ok(rid)
    }

    /// Returns (chunk_count, rechunked). An unchanged body keeps its chunks and embeddings.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_document(&self, doc_id: &str, entity_id: &str, title: &str, uri: &str, body: &str, trust: &str, source_id: &str) -> rusqlite::Result<(usize, bool)> {
        let hash = sha256_hex(body);
        let existing: Option<String> = self.db.prepare_cached("SELECT body_hash FROM documents WHERE id = ?")?.query_row([doc_id], |r| r.get(0)).optional()?;
        if existing.as_deref() == Some(hash.as_str()) {
            let n: i64 = self.db.prepare_cached("SELECT COUNT(*) c FROM chunks WHERE document_id = ?")?.query_row([doc_id], |r| r.get(0))?;
            self.db.prepare_cached("UPDATE documents SET title = ?, uri = ?, updated_at = ? WHERE id = ?")?.execute((title, uri, now(), doc_id))?;
            return Ok((n as usize, false));
        }
        self.db.prepare_cached(
            "INSERT INTO documents (id, entity_id, title, uri, body, body_hash, trust, source_id, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET entity_id=excluded.entity_id, title=excluded.title, uri=excluded.uri, body=excluded.body, \
             body_hash=excluded.body_hash, trust=excluded.trust, updated_at=excluded.updated_at",
        )?.execute((doc_id, entity_id, title, uri, body, &hash, trust, source_id, now()))?;
        self.db.prepare_cached("DELETE FROM chunks_fts WHERE rowid IN (SELECT rowid FROM chunks WHERE document_id = ?)")?.execute([doc_id])?;
        self.db.prepare_cached("DELETE FROM chunks WHERE document_id = ?")?.execute([doc_id])?;
        let mut n = 0;
        let mut ins = self.db.prepare_cached(
            "INSERT INTO chunks (id, document_id, entity_id, ordinal, heading_path, line_start, line_end, content, trust, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )?;
        let mut fts = self.db.prepare_cached("INSERT INTO chunks_fts (rowid, heading_path, content) VALUES (?, ?, ?)")?;
        for c in chunk_markdown(body) {
            ins.execute((format!("{doc_id}:{}", c.ordinal), doc_id, entity_id, c.ordinal as i64, &c.heading_path, c.line_start as i64, c.line_end as i64, &c.content, trust, now()))?;
            fts.execute((self.db.last_insert_rowid(), &c.heading_path, &c.content))?;
            n += 1;
        }
        Ok((n, true))
    }
}

// ---- chunker (kb/chunker.py) ----

const MAX_CHARS: usize = 1600;
const OVERLAP_CHARS: usize = 400;
const MIN_CHARS: usize = 120;

static HEADING: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(#{1,6})\s+(.*?)\s*#*\s*$").unwrap());
static FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*(```|~~~)").unwrap());
static PARA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n").unwrap());

pub struct Chunk {
    pub ordinal: usize,
    pub heading_path: String,
    pub line_start: usize,
    pub line_end: usize,
    pub content: String,
}

struct Section {
    heading_path: String,
    line_start: usize,
    lines: Vec<String>,
}

impl Section {
    fn text(&self) -> String {
        py::strip(&self.lines.join("\n")).to_string()
    }
}

fn sections(md: &str) -> Vec<Section> {
    let mut out = Vec::new();
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut cur = Section { heading_path: String::new(), line_start: 1, lines: vec![] };
    let mut in_fence = false;
    for (i, line) in py::splitlines(md).into_iter().enumerate() {
        let lineno = i + 1;
        if FENCE.is_match(line) {
            in_fence = !in_fence;
            cur.lines.push(line.to_string());
            continue;
        }
        let m = if in_fence { None } else { HEADING.captures(line) };
        let Some(m) = m else {
            cur.lines.push(line.to_string());
            continue;
        };
        if !cur.text().is_empty() {
            out.push(cur);
        }
        let (level, title) = (m[1].len(), py::strip(&m[2]).to_string());
        while stack.last().is_some_and(|(l, _)| *l >= level) {
            stack.pop();
        }
        stack.push((level, title));
        cur = Section { heading_path: stack.iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>().join(" > "), line_start: lineno, lines: vec![line.to_string()] };
    }
    if !cur.text().is_empty() {
        out.push(cur);
    }
    out
}

fn split_long(s: &Section) -> Vec<(String, usize, usize)> {
    let text = s.text();
    if py::clen(&text) <= MAX_CHARS {
        return vec![(text, s.line_start, s.line_start + s.lines.len() - 1)];
    }
    let mut pieces = Vec::new();
    let mut buf = String::new();
    let mut cursor = s.line_start;
    for para in PARA.split(&text) {
        let candidate = if !buf.is_empty() { py::strip(&format!("{buf}\n\n{para}")).to_string() } else { para.to_string() };
        if py::clen(&candidate) > MAX_CHARS && !buf.is_empty() {
            let span = buf.matches('\n').count() + 1;
            pieces.push((buf.clone(), cursor, cursor + span - 1));
            cursor += span;
            buf = py::strip(&format!("{}\n\n{para}", py::tail(&buf, OVERLAP_CHARS))).to_string();
        } else {
            buf = candidate;
        }
    }
    if !py::strip(&buf).is_empty() {
        let span = buf.matches('\n').count() + 1;
        pieces.push((buf, cursor, cursor + span - 1));
    }
    pieces
}

pub fn chunk_markdown(md: &str) -> Vec<Chunk> {
    if py::strip(md).is_empty() {
        return vec![];
    }
    let mut merged: Vec<Section> = Vec::new();
    for s in sections(md) {
        if let Some(last) = merged.last_mut() {
            if py::clen(&last.text()) < MIN_CHARS {
                last.lines.extend(s.lines);
                if last.heading_path.is_empty() {
                    last.heading_path = s.heading_path;
                }
                continue;
            }
        }
        merged.push(s);
    }
    let mut chunks = Vec::new();
    for s in &merged {
        for (text, start, end) in split_long(s) {
            if py::strip(&text).is_empty() {
                continue;
            }
            chunks.push(Chunk { ordinal: chunks.len(), heading_path: s.heading_path.clone(), line_start: start, line_end: end, content: text });
        }
    }
    chunks
}
