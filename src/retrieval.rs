//! Hybrid retrieval: FTS5 keyword, one-hop graph, brute-force vector, fused with RRF.
//! A port of kb/retrieval.py; SQL is kept verbatim so both rank identically.

use crate::py;
use rusqlite::{params_from_iter, Connection, OpenFlags};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const PATH_DEPTH: usize = 30;
const RRF_K: f64 = 60.0;

pub fn open_ro(path: &Path) -> rusqlite::Result<Connection> {
    let uri = format!("file:{}?mode=ro", path.display());
    let c = Connection::open_with_flags(uri, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
    c.busy_timeout(Duration::from_secs(5))?;
    Ok(c)
}

/// Every embedding in memory, reloaded when another connection commits (PRAGMA data_version).
struct Vectors {
    conn: Connection,
    version: i64,
    ids: Vec<String>,
    offs: Vec<(usize, usize)>,
    data: Vec<f32>,
}

impl Vectors {
    fn load(conn: Connection) -> rusqlite::Result<Self> {
        let mut v = Vectors { conn, version: -1, ids: vec![], offs: vec![], data: vec![] };
        v.reload()?;
        Ok(v)
    }
    fn reload(&mut self) -> rusqlite::Result<()> {
        let version: i64 = self.conn.query_row("PRAGMA data_version", [], |r| r.get(0))?;
        let (mut ids, mut offs, mut data) = (Vec::new(), Vec::new(), Vec::new());
        let mut st = self.conn.prepare("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL")?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let id: String = r.get(0)?;
            let blob = r.get_ref(1)?.as_blob().unwrap_or(&[]);
            let start = data.len();
            data.extend(blob.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            ids.push(id);
            offs.push((start, data.len() - start));
        }
        drop(rows);
        drop(st);
        (self.ids, self.offs, self.data, self.version) = (ids, offs, data, version);
        Ok(())
    }
    fn fresh(&mut self) -> rusqlite::Result<()> {
        let v: i64 = self.conn.query_row("PRAGMA data_version", [], |r| r.get(0))?;
        if v != self.version {
            self.reload()?;
        }
        Ok(())
    }
}

pub struct Store {
    pub db: Connection,
    vectors: Arc<Mutex<Option<rusqlite::Result<Vectors>>>>,
    model: Arc<Mutex<Option<Option<crate::bge::Bge>>>>,
}

impl Store {
    /// Opens the store read-only and starts loading vectors on a background thread, so the
    /// first query never pays for the load.
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        let db = open_ro(path)?;
        let vectors = Arc::new(Mutex::new(None));
        let (slot, p) = (vectors.clone(), path.to_path_buf());
        std::thread::spawn(move || {
            let v = open_ro(&p).and_then(Vectors::load);
            *slot.lock().unwrap() = Some(v);
        });
        // The model loads on its own thread too, never on the first query.
        let model = Arc::new(Mutex::new(None));
        let m = model.clone();
        std::thread::spawn(move || {
            let b = crate::bge::Bge::load().ok();
            *m.lock().unwrap() = Some(b);
        });
        Ok(Store { db, vectors, model })
    }

    /// Opens the store read-only without loading vectors or the model (for the hook).
    pub fn open_lite(path: &Path) -> rusqlite::Result<Self> {
        let db = open_ro(path)?;
        Ok(Store { db, vectors: Arc::new(Mutex::new(Some(Err(rusqlite::Error::InvalidQuery)))), model: Arc::new(Mutex::new(Some(None))) })
    }

    fn embed_query(&self, text: &str) -> Option<Vec<f64>> {
        loop {
            let g = self.model.lock().unwrap();
            match g.as_ref() {
                Some(Some(b)) => return Some(b.embed_query(text)?.into_iter().map(f64::from).collect()),
                Some(None) => return None,
                None => {
                    drop(g);
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
    }

    fn with_vectors<T>(&self, f: impl FnOnce(&mut Vectors) -> T) -> Option<T> {
        loop {
            let mut g = self.vectors.lock().unwrap();
            match g.as_mut() {
                Some(Ok(v)) => {
                    if v.fresh().is_err() {
                        return None;
                    }
                    return Some(f(v));
                }
                Some(Err(_)) => return None,
                None => {
                    drop(g);
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
    }
}

pub struct Hit {
    #[allow(dead_code)]
    pub score: f64,
    pub paths: Vec<String>,
    pub heading_path: String,
    pub content: String,
    pub trust: String,
    pub title: String,
    pub uri: String,
    pub entity_kind: String,
}

/// Runs of `[A-Za-z0-9_-]` at least two long, as `re.findall(r"[A-Za-z0-9_-]{2,}", text)`.
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            cur.push(c);
        } else {
            if cur.len() >= 2 {
                out.push(cur.clone());
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
    }
    out
}

fn fts_query(text: &str) -> String {
    words(text).iter().take(24).map(|w| format!("\"{w}\"")).collect::<Vec<_>>().join(" OR ")
}

fn keyword(store: &Store, query: &str, depth: usize) -> rusqlite::Result<Vec<String>> {
    let m = fts_query(query);
    if m.is_empty() {
        return Ok(vec![]);
    }
    let mut st = store.db.prepare_cached(
        "SELECT c.id FROM chunks_fts f JOIN chunks c ON c.rowid = f.rowid \
         WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
    )?;
    let ids = st.query_map((m, depth as i64), |r| r.get(0))?.collect();
    ids
}

fn graph(store: &Store, query: &str, depth: usize) -> rusqlite::Result<Vec<String>> {
    let ws: Vec<String> = words(query).into_iter().take(6).map(|w| w.to_lowercase()).collect();
    if ws.is_empty() {
        return Ok(vec![]);
    }
    let mut ranked: Vec<(String, i64)> = Vec::new();
    let mut pos: HashMap<String, usize> = HashMap::new();
    let mut st = store.db.prepare_cached(
        "SELECT e.id, \
           CASE WHEN LOWER(e.key) = ? THEN 0 \
                WHEN LOWER(e.key) LIKE ? THEN 1 ELSE 2 END AS rank, \
           EXISTS(SELECT 1 FROM chunks c WHERE c.entity_id = e.id) AS has_prose \
         FROM entities e WHERE LOWER(e.key) LIKE ? \
         ORDER BY rank, has_prose DESC, LENGTH(e.key) LIMIT 15",
    )?;
    for w in &ws {
        let rows: Vec<(String, i64, i64)> = st
            .query_map((w.as_str(), format!("{w}%"), format!("%{w}%")), |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (id, rank, prose) in rows {
            let score = rank - if prose != 0 { 1 } else { 0 };
            match pos.get(&id) {
                Some(&i) => {
                    if score < ranked[i].1 {
                        ranked[i].1 = score;
                    }
                }
                None => {
                    pos.insert(id.clone(), ranked.len());
                    ranked.push((id, score));
                }
            }
        }
    }
    if ranked.is_empty() {
        return Ok(vec![]);
    }
    ranked.sort_by_key(|(_, s)| *s); // stable, like sorted()
    let ids: Vec<String> = ranked.into_iter().take(25).map(|(i, _)| i).collect();
    let marks = vec!["?"; ids.len()].join(",");
    let sql = format!("SELECT DISTINCT src_id, dst_id FROM relations WHERE src_id IN ({marks}) OR dst_id IN ({marks}) LIMIT 200");
    let mut st = store.db.prepare(&sql)?;
    let both: Vec<&String> = ids.iter().chain(ids.iter()).collect();
    let mut reachable: Vec<String> = ids.clone();
    let mut seen: std::collections::HashSet<String> = ids.iter().cloned().collect();
    let pairs: Vec<(String, String)> = st.query_map(params_from_iter(both), |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
    for (a, b) in pairs {
        for x in [a, b] {
            if seen.insert(x.clone()) {
                reachable.push(x);
            }
        }
    }
    let marks = vec!["?"; reachable.len()].join(",");
    let sql = format!("SELECT id FROM chunks WHERE entity_id IN ({marks}) LIMIT ?");
    let mut st = store.db.prepare(&sql)?;
    let mut params: Vec<rusqlite::types::Value> = reachable.into_iter().map(rusqlite::types::Value::Text).collect();
    params.push(rusqlite::types::Value::Integer(depth as i64));
    let out = st.query_map(params_from_iter(params), |r| r.get(0))?.collect();
    out
}

/// Query embedding from Ollama. None means the provider is unavailable, which drops the
/// vector path rather than failing the search.
fn vector(store: &Store, query: &str, depth: usize) -> Option<Vec<String>> {
    store
        .with_vectors(|v| {
            if v.ids.is_empty() {
                return Some(vec![]);
            }
            let q = store.embed_query(query)?;
            let mut scored: Vec<(f64, &str)> = Vec::with_capacity(v.ids.len());
            for (i, &(o, n)) in v.offs.iter().enumerate() {
                if n != q.len() {
                    continue; // Stale signature; skip rather than compare nonsense.
                }
                let row = &v.data[o..o + n];
                scored.push((py::fsum(row.iter().zip(&q).map(|(a, b)| *a as f64 * b)), v.ids[i].as_str()));
            }
            // sort(reverse=True) on (score, id) tuples.
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(a.1)));
            Some(scored.into_iter().take(depth).map(|(_, id)| id.to_string()).collect())
        })
        .flatten()
}

pub fn search(store: &Store, query: &str, limit: usize) -> rusqlite::Result<Vec<Hit>> {
    let mut paths: Vec<(&str, Vec<String>)> = vec![("keyword", keyword(store, query, PATH_DEPTH)?), ("graph", graph(store, query, PATH_DEPTH)?)];
    if let Some(v) = vector(store, query, PATH_DEPTH) {
        paths.push(("vector", v));
    }
    let mut order: Vec<String> = Vec::new();
    let mut scores: HashMap<String, f64> = HashMap::new();
    let mut found_by: HashMap<String, Vec<String>> = HashMap::new();
    for (path, ids) in &paths {
        for (rank, cid) in ids.iter().enumerate() {
            let e = scores.entry(cid.clone()).or_insert_with(|| {
                order.push(cid.clone());
                0.0
            });
            *e += 1.0 / (RRF_K + rank as f64 + 1.0);
            found_by.entry(cid.clone()).or_default().push(path.to_string());
        }
    }
    if scores.is_empty() {
        return Ok(vec![]);
    }
    let mut top: Vec<(String, f64)> = order.into_iter().map(|c| {
        let s = scores[&c];
        (c, s)
    }).collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable: ties keep first-seen order
    top.truncate(limit);
    let marks = vec!["?"; top.len()].join(",");
    let sql = format!(
        "SELECT c.id, c.heading_path, c.content, c.trust, d.title, d.uri, e.kind AS entity_kind \
         FROM chunks c LEFT JOIN documents d ON d.id = c.document_id \
         LEFT JOIN entities e ON e.id = c.entity_id WHERE c.id IN ({marks})"
    );
    let mut st = store.db.prepare(&sql)?;
    let s = |r: &rusqlite::Row, i: usize| -> rusqlite::Result<String> { Ok(r.get::<_, Option<String>>(i)?.unwrap_or_default()) };
    let rows: HashMap<String, [String; 6]> = st
        .query_map(params_from_iter(top.iter().map(|(c, _)| c)), |r| Ok((r.get(0)?, [s(r, 1)?, s(r, 2)?, s(r, 3)?, s(r, 4)?, s(r, 5)?, s(r, 6)?])))?
        .collect::<rusqlite::Result<_>>()?;
    let mut hits = Vec::new();
    for (cid, score) in top {
        if let Some([heading_path, content, trust, title, uri, entity_kind]) = rows.get(&cid).cloned() {
            hits.push(Hit { score, paths: found_by.remove(&cid).unwrap_or_default(), heading_path, content, trust, title, uri, entity_kind });
        }
    }
    Ok(hits)
}
