//! Chunk embeddings, in process with bge-small (see bge.rs). Vectors are unit-normalised,
//! stored as little-endian f32 and gated by a `<model>:<dim>` signature, so a model change
//! re-embeds instead of mixing vectors.

use crate::bge::{Bge, BATCH, SIG};
use crate::store::Writer;

pub const MODEL: &str = "bge-small-en-v1.5";

/// Embeds every chunk whose signature is missing or stale, `limit` at most (0 = all).
/// `progress` is called after each committed batch with (done, pending).
/// Err(message) when the model cannot load; keyword and graph search work without it.
pub fn embed_store_with(w: &Writer, limit: usize, progress: &mut dyn FnMut(usize, usize)) -> Result<(usize, usize), String> {
    let sql = format!(
        "SELECT id, heading_path, content FROM chunks WHERE embedding IS NULL OR embedding_sig IS NULL OR embedding_sig != ? ORDER BY id{}",
        if limit > 0 { format!(" LIMIT {limit}") } else { String::new() }
    );
    let mut rows: Vec<(String, String)> = (|| {
        let mut st = w.db.prepare(&sql)?;
        let r = st
            .query_map([SIG], |r| {
                let (id, h, c): (String, Option<String>, String) = (r.get(0)?, r.get(1)?, r.get(2)?);
                Ok((id, match h.filter(|h| !h.is_empty()) { Some(h) => format!("{h}\n\n{c}"), None => c }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>();
        r
    })()
    .map_err(|e| e.to_string())?;
    let pending = rows.len();
    if pending == 0 {
        return Ok((0, 0));
    }
    let model = Bge::load()?;
    // Length-sorted so each batch pads little.
    rows.sort_by_key(|(_, t)| t.len());
    let mut done = 0;
    for group in rows.chunks(BATCH * 64) {
        let mut vecs = Vec::with_capacity(group.len());
        for b in group.chunks(BATCH) {
            let texts: Vec<String> = b.iter().map(|(_, t)| t.clone()).collect();
            vecs.extend(model.embed_docs(&texts)?);
        }
        (|| -> rusqlite::Result<()> {
            w.db.execute_batch("BEGIN")?;
            let mut up = w.db.prepare_cached("UPDATE chunks SET embedding = ?, embedding_sig = ? WHERE id = ?")?;
            for ((id, _), v) in group.iter().zip(&vecs) {
                let blob: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                up.execute((blob, SIG, id))?;
            }
            drop(up);
            w.db.execute_batch("COMMIT")
        })()
        .map_err(|e| e.to_string())?;
        done += group.len();
        progress(done, pending);
    }
    Ok((pending, done))
}

pub fn embed_store(w: &Writer, limit: usize) -> Result<(usize, usize), String> {
    embed_store_with(w, limit, &mut |_, _| {})
}
