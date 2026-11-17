// SPDX-License-Identifier: AGPL-3.0-or-later
//! Single-worker data-loader throughput: `cargo run --release -p yolo-data --example loaderbench -- <data.yaml> [imgsz] [batches]`.
use std::sync::Arc;
use std::time::Instant;
use yolo_data::augment::AugmentConfig;
use yolo_data::{DataConfig, Loader, LoaderConfig, YoloDataset};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let data = DataConfig::load(std::path::Path::new(&args[1]))?;
    let imgsz: usize = args.get(2).map_or(Ok(640), |s| s.parse())?;
    let batches: usize = args.get(3).map_or(Ok(30), |s| s.parse())?;
    // LOADER_CACHE=1: RAM cache of resized images; the second pass then shows the cached cost
    let cache = std::env::var_os("LOADER_CACHE").is_some();
    let ds = YoloDataset::open(&data.train, data.names.len())?;
    let ds = Arc::new(if cache { ds.with_ram_cache(imgsz) } else { ds });
    for augment in if cache { vec![true, true, false] } else { vec![true, false] } {
        let cfg = LoaderConfig {
            batch: 8, imgsz, shuffle: true, augment: augment.then(AugmentConfig::default), workers: 1, seed: 0, drop_last: true,
        };
        let loader = Loader::new(ds.clone(), cfg);
        let t = Instant::now();
        let mut n = 0;
        for b in loader.epoch(0).into_iter().take(batches) {
            n += b?.labels.len();
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        println!("augment {augment}: {ms:.2} ms/image on one worker ({:.0} img/s)", 1e3 / ms);
    }
    Ok(())
}
