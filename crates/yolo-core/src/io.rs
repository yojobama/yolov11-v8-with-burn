// SPDX-License-Identifier: AGPL-3.0-or-later
//! Weight and metadata (de)serialisation. Weights are SafeTensors with yolo-core module paths.
use crate::{Scale, Version, Yolo, YoloConfig};
use anyhow::{Context, Result, bail};
use burn::store::{ModuleSnapshot, SafetensorsStore};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Sidecar `<weights>.json` describing a checkpoint.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Meta {
    pub model: String,
    pub num_classes: usize,
    pub names: Vec<String>,
    pub imgsz: usize,
    #[serde(default)]
    pub epoch: usize,
}

pub fn model_name(cfg: &YoloConfig) -> String {
    let v = match cfg.version {
        Version::V8 => "v8",
        Version::V11 => "v11",
    };
    let s = match cfg.scale {
        Scale::N => "n",
        Scale::S => "s",
        Scale::M => "m",
        Scale::L => "l",
        Scale::X => "x",
    };
    format!("{v}{s}")
}

fn store(path: &Path) -> SafetensorsStore {
    SafetensorsStore::from_file(path).skip_enum_variants(true).overwrite(true)
}

pub fn meta_path(weights: &Path) -> std::path::PathBuf {
    weights.with_extension("json")
}

pub fn save_weights(yolo: &Yolo, path: &Path, meta: &Meta) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut st = store(path);
    yolo.net.save_into(&mut st).map_err(|e| anyhow::anyhow!("saving {}: {e}", path.display()))?;
    std::fs::write(meta_path(path), serde_json::to_string_pretty(meta)?)?;
    Ok(())
}

/// Load weights into `yolo`. Fails when tensors are missing or mismatched.
pub fn load_weights(yolo: &mut Yolo, path: &Path) -> Result<()> {
    let mut st = store(path);
    let res = yolo.net.load_from(&mut st).map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?;
    if !res.errors.is_empty() {
        bail!("errors loading {}: {:?}", path.display(), res.errors);
    }
    if !res.missing.is_empty() {
        bail!("{} tensors missing in {} (first: {:?})", res.missing.len(), path.display(), res.missing.first());
    }
    Ok(())
}

/// Tensor names and shapes of a SafeTensors buffer.
fn shapes(bytes: &[u8]) -> Result<std::collections::BTreeMap<String, Vec<usize>>> {
    let st = safetensors::SafeTensors::deserialize(bytes)?;
    Ok(st.tensors().into_iter().map(|(n, v)| (n, v.shape().to_vec())).collect())
}

/// Load the tensors of `path` whose name and shape match `yolo` (transfer learning, e.g. COCO weights into a model
/// with another class count: the class-output convolutions keep their fresh initialisation). Returns
/// `(loaded, skipped for a shape mismatch, left at initialisation)`.
pub fn load_weights_transfer(yolo: &mut Yolo, path: &Path) -> Result<(usize, Vec<String>, usize)> {
    let mut own = SafetensorsStore::from_bytes(None).skip_enum_variants(true);
    yolo.net.save_into(&mut own).map_err(|e| anyhow::anyhow!("snapshot of the model: {e}"))?;
    let own = shapes(&own.get_bytes().map_err(|e| anyhow::anyhow!("snapshot of the model: {e}"))?)?;
    let file = shapes(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
    let mut keep = Vec::new();
    let mut mismatched = Vec::new();
    for (name, shape) in &file {
        match own.get(name) {
            Some(s) if s == shape => keep.push(name.clone()),
            Some(_) => mismatched.push(name.clone()),
            None => {}
        }
    }
    let escape = |n: &str| n.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c.to_string() } else { format!("\\{c}") }).collect::<String>();
    let filter = burn::store::PathFilter::new().with_regexes(keep.iter().map(|n| format!("^{}$", escape(n))));
    let mut st = store(path).filter(filter).allow_partial(true);
    let res = yolo.net.load_from(&mut st).map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?;
    if !res.errors.is_empty() {
        bail!("errors loading {}: {:?}", path.display(), res.errors);
    }
    Ok((keep.len(), mismatched, own.len() - keep.len()))
}

pub fn read_meta(weights: &Path) -> Result<Meta> {
    let p = meta_path(weights);
    serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?)
        .with_context(|| format!("parsing {}", p.display()))
}
