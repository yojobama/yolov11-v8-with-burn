// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::augment::{AugmentConfig, train_sample};
use crate::dataset::{Label, YoloDataset};
use crate::rng::Rng;
use anyhow::Result;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct LoaderConfig {
    pub batch: usize,
    pub imgsz: usize,
    pub shuffle: bool,
    /// Apply training augmentation (otherwise plain letterbox).
    pub augment: Option<AugmentConfig>,
    pub workers: usize,
    pub seed: u64,
    pub drop_last: bool,
}

/// One batch: images CHW 8-bit RGB plus labels per image (pixel xyxy in the input frame). The bytes go to the GPU
/// as-is and are scaled to [0, 1] there (4x less host work and upload than f32).
pub struct Batch {
    /// `[B, 3, S, S]` flattened
    pub images: Vec<u8>,
    pub labels: Vec<Vec<Label>>,
    pub size: usize,
}

pub struct Loader {
    ds: Arc<YoloDataset>,
    cfg: LoaderConfig,
}

impl Loader {
    pub fn new(ds: Arc<YoloDataset>, cfg: LoaderConfig) -> Self {
        Self { ds, cfg }
    }

    /// Change the training augmentation from the next [`epoch`](Self::epoch) on (e.g. to turn mosaic off).
    pub fn set_augment(&mut self, augment: Option<AugmentConfig>) {
        self.cfg.augment = augment;
    }

    pub fn num_batches(&self) -> usize {
        let n = self.ds.len();
        if self.cfg.drop_last { n / self.cfg.batch } else { n.div_ceil(self.cfg.batch) }
    }

    /// Start an epoch. Batches arrive from worker threads (order is not guaranteed).
    pub fn epoch(&self, epoch: u64) -> Receiver<Result<Batch>> {
        let n = self.ds.len();
        let mut order: Vec<usize> = (0..n).collect();
        if self.cfg.shuffle {
            Rng::new(self.cfg.seed ^ epoch.wrapping_mul(0x9E37)).shuffle(&mut order);
        }
        let order = Arc::new(order);
        let next = Arc::new(AtomicUsize::new(0));
        let nb = self.num_batches();
        let (tx, rx) = sync_channel(self.cfg.workers.max(1) * 2);
        for _ in 0..self.cfg.workers.max(1) {
            let (ds, order, next, tx, cfg) = (self.ds.clone(), order.clone(), next.clone(), tx.clone(), self.cfg.clone());
            std::thread::spawn(move || {
                loop {
                    let b = next.fetch_add(1, Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let idxs = &order[b * cfg.batch..((b + 1) * cfg.batch).min(order.len())];
                    // seeded by batch, not by worker, so a run's augmentation does not depend on thread scheduling
                    let mut rng = Rng::new(cfg.seed ^ (epoch << 20) ^ ((b as u64) << 4));
                    if tx.send(make_batch(&ds, idxs, &cfg, &mut rng)).is_err() {
                        break;
                    }
                }
            });
        }
        rx
    }
}

fn make_batch(ds: &YoloDataset, idxs: &[usize], cfg: &LoaderConfig, rng: &mut Rng) -> Result<Batch> {
    let s = cfg.imgsz;
    let mut images = vec![0u8; idxs.len() * 3 * s * s];
    let mut labels = Vec::with_capacity(idxs.len());
    for (bi, &i) in idxs.iter().enumerate() {
        let sample = match &cfg.augment {
            Some(a) => train_sample(ds, i, s, a, rng)?,
            None => ds.load_letterbox(i, s)?,
        };
        let base = bi * 3 * s * s;
        // HWC -> CHW
        let (plane, raw) = (s * s, sample.img.as_raw());
        let (r, rest) = images[base..base + 3 * plane].split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        for (o, px) in raw.as_chunks::<3>().0.iter().enumerate() {
            r[o] = px[0];
            g[o] = px[1];
            b[o] = px[2];
        }
        labels.push(sample.labels);
    }
    Ok(Batch { images, labels, size: s })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::augment::AugmentConfig;
    use crate::dataset::{DataConfig, YoloDataset};
    use crate::synth;

    fn dataset(tag: &str, n: usize) -> (Arc<YoloDataset>, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("yolo_loader_{tag}_{}", std::process::id()));
        synth::generate(&dir, n, 2, 48, 7).unwrap();
        let cfg = DataConfig::load(&dir.join("data.yaml")).unwrap();
        (Arc::new(YoloDataset::open(&cfg.train, 3).unwrap()), dir)
    }

    #[test]
    fn epoch_yields_all_batches_in_range() {
        let (ds, dir) = dataset("aug", 10);
        let cfg = LoaderConfig { batch: 4, imgsz: 48, shuffle: true, augment: Some(AugmentConfig::default()), workers: 3, seed: 1, drop_last: true };
        let loader = Loader::new(ds, cfg);
        assert_eq!(loader.num_batches(), 2);
        let batches: Vec<Batch> = loader.epoch(0).into_iter().map(|b| b.unwrap()).collect();
        assert_eq!(batches.len(), 2);
        for b in batches {
            assert_eq!(b.images.len(), 4 * 3 * 48 * 48);
            for ls in &b.labels {
                for l in ls {
                    assert!(l.x1 >= 0.0 && l.y1 >= 0.0 && l.x2 <= 48.0 && l.y2 <= 48.0 && l.x2 > l.x1 && l.y2 > l.y1 && l.cls < 3);
                }
            }
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn eval_loader_keeps_every_image_without_augmentation() {
        let (ds, dir) = dataset("eval", 7);
        let cfg = LoaderConfig { batch: 3, imgsz: 48, shuffle: false, augment: None, workers: 2, seed: 0, drop_last: false };
        let loader = Loader::new(ds, cfg);
        let total: usize = loader.epoch(0).into_iter().map(|b| b.unwrap().labels.len()).sum();
        assert_eq!(total, 7);
        std::fs::remove_dir_all(dir).ok();
    }
}
