// SPDX-License-Identifier: AGPL-3.0-or-later
//! Deterministic synthetic detection dataset (coloured shapes) for smoke tests and overfit gates.
use crate::rng::Rng;
use anyhow::Result;
use image::{Rgb, RgbImage};
use std::path::Path;

pub const CLASSES: [&str; 3] = ["square", "disc", "bar"];

fn draw(img: &mut RgbImage, cls: usize, x1: u32, y1: u32, x2: u32, y2: u32) {
    let col = [Rgb([220, 40, 40]), Rgb([40, 200, 60]), Rgb([50, 80, 230])][cls];
    let (cx, cy) = ((x1 + x2) as f32 / 2.0, (y1 + y2) as f32 / 2.0);
    let (rx, ry) = ((x2 - x1) as f32 / 2.0, (y2 - y1) as f32 / 2.0);
    for y in y1..y2 {
        for x in x1..x2 {
            let inside = if cls == 1 {
                let (dx, dy) = ((x as f32 + 0.5 - cx) / rx, (y as f32 + 0.5 - cy) / ry);
                dx * dx + dy * dy <= 1.0
            } else {
                true
            };
            if inside {
                img.put_pixel(x, y, col);
            }
        }
    }
}

/// Write `n_train`/`n_val` images of `size`x`size` with 1-3 shapes each, plus `data.yaml`.
pub fn generate(dir: &Path, n_train: usize, n_val: usize, size: u32, seed: u64) -> Result<()> {
    for (split, n) in [("train", n_train), ("val", n_val)] {
        std::fs::create_dir_all(dir.join(format!("images/{split}")))?;
        std::fs::create_dir_all(dir.join(format!("labels/{split}")))?;
        let mut rng = Rng::new(seed ^ if split == "val" { 0xABCD } else { 0 });
        for i in 0..n {
            let mut img = RgbImage::from_pixel(size, size, Rgb([200, 200, 200]));
            for p in img.pixels_mut() {
                let g = rng.below(20) as u8;
                *p = Rgb([180 + g, 180 + g, 180 + g]);
            }
            let mut txt = String::new();
            for _ in 0..1 + rng.below(3) {
                let cls = rng.below(3);
                let (w, h) = match cls {
                    2 => (size / 3 + rng.below(size as usize / 5) as u32, size / 10 + rng.below(size as usize / 12) as u32),
                    _ => {
                        let s = size / 5 + rng.below(size as usize / 4) as u32;
                        (s, s)
                    }
                };
                let x1 = rng.below((size - w) as usize) as u32;
                let y1 = rng.below((size - h) as usize) as u32;
                draw(&mut img, cls, x1, y1, x1 + w, y1 + h);
                let sz = size as f32;
                txt.push_str(&format!(
                    "{cls} {:.6} {:.6} {:.6} {:.6}\n",
                    (x1 as f32 + w as f32 / 2.0) / sz,
                    (y1 as f32 + h as f32 / 2.0) / sz,
                    w as f32 / sz,
                    h as f32 / sz
                ));
            }
            img.save(dir.join(format!("images/{split}/{i:05}.png")))?;
            std::fs::write(dir.join(format!("labels/{split}/{i:05}.txt")), txt)?;
        }
    }
    let names: String = CLASSES.iter().enumerate().map(|(i, n)| format!("  {i}: {n}\n")).collect();
    std::fs::write(dir.join("data.yaml"), format!("path: .\ntrain: images/train\nval: images/val\nnames:\n{names}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{DataConfig, YoloDataset};

    #[test]
    fn generated_dataset_loads_back() {
        let dir = std::env::temp_dir().join(format!("yolo_synth_test_{}", std::process::id()));
        generate(&dir, 4, 2, 64, 1).unwrap();
        let cfg = DataConfig::load(&dir.join("data.yaml")).unwrap();
        assert_eq!(cfg.names.len(), 3);
        let ds = YoloDataset::open(&cfg.train, 3).unwrap();
        assert_eq!(ds.len(), 4);
        let s = ds.load_letterbox(0, 64).unwrap();
        assert!(!s.labels.is_empty());
        for l in &s.labels {
            assert!(l.x2 > l.x1 && l.y2 > l.y1 && l.x2 <= 64.5);
        }
        std::fs::remove_dir_all(dir).ok();
    }
}
