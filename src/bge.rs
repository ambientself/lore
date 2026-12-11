//! In-process embeddings with BAAI/bge-small-en-v1.5 (384-d) on candle: CLS pooling, unit
//! norm, F32 (F16 on Metal gives NaN), and the bge query prefix. Settled by the bake-off (D1).

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use std::path::PathBuf;
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

pub const SIG: &str = "bge-small-en-v1.5:384";
const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";
const MAX_LEN: usize = 512;
/// Length-sorted batches still pad to the longest member; 4 was fastest on Metal.
pub const BATCH: usize = 4;

/// `$LORE_MODEL_DIR`, else `$XDG_DATA_HOME/lore/models/bge-small-en-v1.5`, else `~/.local/share/...`.
pub fn model_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("LORE_MODEL_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(d);
    }
    let data = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share"));
    data.join("lore/models/bge-small-en-v1.5")
}

pub struct Bge {
    model: BertModel,
    tok: Tokenizer,
    dev: Device,
}

impl Bge {
    pub fn load() -> Result<Self, String> {
        let dir = model_dir();
        let e = |what: &str, err: &dyn std::fmt::Display| format!("bge-small model in {}: {what}: {err}", dir.display());
        let cfg: Config = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|x| e("config.json", &x))
            .and_then(|s| serde_json::from_str(&s).map_err(|x| e("config.json", &x)))?;
        let mut tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|x| e("tokenizer.json", &x))?;
        tok.with_truncation(Some(TruncationParams { max_length: MAX_LEN, ..Default::default() })).map_err(|x| e("tokenizer", &x))?;
        tok.with_padding(Some(PaddingParams::default()));
        let weights = dir.join("model.safetensors");
        let build = |dev: &Device| -> candle_core::Result<BertModel> {
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, dev)? };
            BertModel::load(vb, &cfg)
        };
        // Metal when it works, CPU (Accelerate) otherwise.
        if std::env::var_os("LORE_CPU").is_none() {
            if let Ok(dev) = Device::new_metal(0) {
                if let Ok(model) = build(&dev) {
                    return Ok(Bge { model, tok, dev });
                }
            }
        }
        let dev = Device::Cpu;
        let model = build(&dev).map_err(|x| e("model.safetensors", &x))?;
        Ok(Bge { model, tok, dev })
    }

    fn forward(&self, texts: &[String]) -> candle_core::Result<Vec<Vec<f32>>> {
        let enc = self.tok.encode_batch(texts.to_vec(), true).map_err(candle_core::Error::wrap)?;
        let ids: Vec<Tensor> = enc.iter().map(|x| Tensor::new(x.get_ids(), &self.dev)).collect::<candle_core::Result<_>>()?;
        let mask: Vec<Tensor> = enc.iter().map(|x| Tensor::new(x.get_attention_mask(), &self.dev)).collect::<candle_core::Result<_>>()?;
        let (ids, mask) = (Tensor::stack(&ids, 0)?, Tensor::stack(&mask, 0)?);
        let h = self.model.forward(&ids, &ids.zeros_like()?, Some(&mask))?;
        let cls = h.narrow(1, 0, 1)?.squeeze(1)?.to_dtype(DType::F32)?;
        let norm = cls.sqr()?.sum_keepdim(1)?.sqrt()?;
        cls.broadcast_div(&norm)?.to_device(&Device::Cpu)?.to_vec2::<f32>()
    }

    /// Embeds stored text (no prefix).
    pub fn embed_docs(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        self.forward(texts).map_err(|e| e.to_string())
    }

    /// Embeds a search query, with the bge retrieval prefix.
    pub fn embed_query(&self, q: &str) -> Option<Vec<f32>> {
        self.forward(&[format!("{QUERY_PREFIX}{q}")]).ok()?.into_iter().next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs only where the model is installed.
    #[test]
    fn related_text_scores_higher() {
        if !model_dir().join("model.safetensors").exists() {
            return;
        }
        let b = Bge::load().unwrap();
        let q = b.embed_query("certificate rate limit").unwrap();
        let d = b.embed_docs(&["Let's Encrypt allows 50 new certificates per week per registered domain.".into(), "Atlantis holds a lock on the plan until it is applied.".into()]).unwrap();
        let dot = |v: &Vec<f32>| v.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>();
        assert_eq!(q.len(), 384);
        assert!((d[0].iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(dot(&d[0]) > dot(&d[1]) + 0.05, "{} vs {}", dot(&d[0]), dot(&d[1]));
    }
}
