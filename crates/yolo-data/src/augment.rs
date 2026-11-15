// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::dataset::{Label, Sample, YoloDataset};
use crate::rng::Rng;
use anyhow::Result;
use image::{Rgb, RgbImage};

#[derive(Clone, Copy, Debug)]
pub struct AugmentConfig {
    pub mosaic: f32,
    pub scale: f32,
    pub translate: f32,
    pub flip_lr: f32,
    pub hsv_h: f32,
    pub hsv_s: f32,
    pub hsv_v: f32,
}

impl Default for AugmentConfig {
    fn default() -> Self {
        Self { mosaic: 1.0, scale: 0.5, translate: 0.1, flip_lr: 0.5, hsv_h: 0.015, hsv_s: 0.7, hsv_v: 0.4 }
    }
}

/// Build one training sample: optional mosaic, random scale/translate, flip, HSV jitter.
pub fn train_sample(ds: &YoloDataset, idx: usize, size: usize, cfg: &AugmentConfig, rng: &mut Rng) -> Result<Sample> {
    let big = if rng.f32() < cfg.mosaic {
        mosaic(ds, idx, size, rng)?
    } else {
        // single image centred on a 2s canvas so the same affine path applies
        let s = ds.load_resized(idx, size)?;
        let mut canvas = RgbImage::from_pixel(2 * size as u32, 2 * size as u32, Rgb([114; 3]));
        let ox = size as u32 + size as u32 / 2 - s.img.width() / 2 - size as u32 / 2;
        let oy = size as u32 + size as u32 / 2 - s.img.height() / 2 - size as u32 / 2;
        image::imageops::replace(&mut canvas, &s.img, ox as i64, oy as i64);
        let labels = s.labels.iter().map(|l| shift(l, ox as f32, oy as f32)).collect();
        Sample { img: canvas, labels }
    };
    let mut out = affine(big, size, cfg, rng);
    if rng.f32() < cfg.flip_lr {
        flip_lr(&mut out);
    }
    hsv_jitter(&mut out.img, cfg, rng);
    Ok(out)
}

fn shift(l: &Label, dx: f32, dy: f32) -> Label {
    Label { cls: l.cls, x1: l.x1 + dx, y1: l.y1 + dy, x2: l.x2 + dx, y2: l.y2 + dy }
}

/// 4-image mosaic on a 2s x 2s canvas around a random centre.
pub fn mosaic(ds: &YoloDataset, idx: usize, s: usize, rng: &mut Rng) -> Result<Sample> {
    let sz = s as i64;
    let xc = rng.range(s as f32 * 0.5, s as f32 * 1.5) as i64;
    let yc = rng.range(s as f32 * 0.5, s as f32 * 1.5) as i64;
    let mut canvas = RgbImage::from_pixel(2 * s as u32, 2 * s as u32, Rgb([114; 3]));
    let mut labels = Vec::new();
    let mut ids = [idx, 0, 0, 0];
    for id in ids.iter_mut().skip(1) {
        *id = rng.below(ds.len());
    }
    for (k, &id) in ids.iter().enumerate() {
        let im = ds.load_resized(id, s)?;
        let (w, h) = (im.img.width() as i64, im.img.height() as i64);
        // top-left of the placed image in canvas coordinates (as in the YOLOv5 mosaic layout)
        let (px, py) = match k {
            0 => (xc - w, yc - h),
            1 => (xc, yc - h),
            2 => (xc - w, yc),
            _ => (xc, yc),
        };
        let _ = sz;
        image::imageops::replace(&mut canvas, &im.img, px, py);
        labels.extend(im.labels.iter().map(|l| shift(l, px as f32, py as f32)));
    }
    // clip labels to the canvas and drop empties
    let cw = 2.0 * s as f32;
    let labels = labels.into_iter().filter_map(|l| clip(l, cw, cw)).collect();
    Ok(Sample { img: canvas, labels })
}

fn clip(l: Label, w: f32, h: f32) -> Option<Label> {
    let c = Label { cls: l.cls, x1: l.x1.clamp(0.0, w), y1: l.y1.clamp(0.0, h), x2: l.x2.clamp(0.0, w), y2: l.y2.clamp(0.0, h) };
    (c.x2 - c.x1 > 2.0 && c.y2 - c.y1 > 2.0).then_some(c)
}

/// Random scale + translate of a 2s x 2s source into an s x s output (centre-anchored).
pub fn affine(src: Sample, s: usize, cfg: &AugmentConfig, rng: &mut Rng) -> Sample {
    let scale = rng.range(1.0 - cfg.scale, 1.0 + cfg.scale);
    let tx = rng.range(0.5 - cfg.translate, 0.5 + cfg.translate) * s as f32;
    let ty = rng.range(0.5 - cfg.translate, 0.5 + cfg.translate) * s as f32;
    let c = s as f32; // source centre
    let mut out = RgbImage::from_pixel(s as u32, s as u32, Rgb([114; 3]));
    let (sw, sh) = (src.img.width() as f32, src.img.height() as f32);
    for y in 0..s as u32 {
        for x in 0..s as u32 {
            let sx = (x as f32 + 0.5 - tx) / scale + c;
            let sy = (y as f32 + 0.5 - ty) / scale + c;
            if sx >= 0.0 && sy >= 0.0 && sx < sw - 1.0 && sy < sh - 1.0 {
                out.put_pixel(x, y, bilinear(&src.img, sx, sy));
            }
        }
    }
    let labels = src
        .labels
        .into_iter()
        .filter_map(|l| {
            let area0 = (l.x2 - l.x1) * (l.y2 - l.y1) * scale * scale;
            let n = Label {
                cls: l.cls,
                x1: (l.x1 - c) * scale + tx,
                y1: (l.y1 - c) * scale + ty,
                x2: (l.x2 - c) * scale + tx,
                y2: (l.y2 - c) * scale + ty,
            };
            let cl = clip(n, s as f32, s as f32)?;
            let area1 = (cl.x2 - cl.x1) * (cl.y2 - cl.y1);
            (area1 / (area0 + 1e-9) > 0.1).then_some(cl)
        })
        .collect();
    Sample { img: out, labels }
}

fn bilinear(img: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx: u32, yy: u32| img.get_pixel(xx, yy).0;
    let (a, b, c, d) = (p(x0, y0), p(x0 + 1, y0), p(x0, y0 + 1), p(x0 + 1, y0 + 1));
    let mut o = [0u8; 3];
    for i in 0..3 {
        let top = a[i] as f32 * (1.0 - fx) + b[i] as f32 * fx;
        let bot = c[i] as f32 * (1.0 - fx) + d[i] as f32 * fx;
        o[i] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    Rgb(o)
}

pub fn flip_lr(s: &mut Sample) {
    image::imageops::flip_horizontal_in_place(&mut s.img);
    let w = s.img.width() as f32;
    for l in &mut s.labels {
        let (a, b) = (w - l.x2, w - l.x1);
        l.x1 = a;
        l.x2 = b;
    }
}

/// HSV gain jitter in the Ultralytics style (multiplicative gains drawn once per image).
pub fn hsv_jitter(img: &mut RgbImage, cfg: &AugmentConfig, rng: &mut Rng) {
    if cfg.hsv_h == 0.0 && cfg.hsv_s == 0.0 && cfg.hsv_v == 0.0 {
        return;
    }
    let gh = rng.range(-1.0, 1.0) * cfg.hsv_h;
    let gs = 1.0 + rng.range(-1.0, 1.0) * cfg.hsv_s;
    let gv = 1.0 + rng.range(-1.0, 1.0) * cfg.hsv_v;
    for p in img.pixels_mut() {
        let (h, s, v) = rgb_to_hsv(p.0);
        let h = (h + gh).rem_euclid(1.0);
        *p = Rgb(hsv_to_rgb(h, (s * gs).clamp(0.0, 1.0), (v * gv).clamp(0.0, 1.0)));
    }
}

fn rgb_to_hsv(c: [u8; 3]) -> (f32, f32, f32) {
    let (r, g, b) = (c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let h = if d == 0.0 {
        0.0
    } else if mx == r {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if mx == g {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    (h, if mx == 0.0 { 0.0 } else { d / mx }, mx)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [u8; 3] {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    let (r, g, b) = match (i as i32).rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0).round() as u8, (g * 255.0).round() as u8, (b * 255.0).round() as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flip_mirrors_boxes() {
        let mut s = Sample { img: RgbImage::new(100, 10), labels: vec![Label { cls: 0, x1: 10.0, y1: 0.0, x2: 30.0, y2: 5.0 }] };
        flip_lr(&mut s);
        assert_eq!((s.labels[0].x1, s.labels[0].x2), (70.0, 90.0));
    }

    #[test]
    fn hsv_roundtrip_is_close() {
        for c in [[10u8, 200, 30], [255, 0, 0], [128, 128, 128], [0, 0, 0], [250, 250, 5]] {
            let (h, s, v) = rgb_to_hsv(c);
            let b = hsv_to_rgb(h, s, v);
            for i in 0..3 {
                assert!((b[i] as i32 - c[i] as i32).abs() <= 1, "{c:?} -> {b:?}");
            }
        }
    }

    #[test]
    fn affine_identity_keeps_box_inside() {
        let cfg = AugmentConfig { scale: 0.0, translate: 0.0, ..Default::default() };
        let s = Sample { img: RgbImage::from_pixel(64, 64, Rgb([1, 2, 3])), labels: vec![Label { cls: 1, x1: 28.0, y1: 28.0, x2: 40.0, y2: 40.0 }] };
        let o = affine(s, 32, &cfg, &mut Rng::new(1));
        assert_eq!(o.labels.len(), 1);
        assert!((o.labels[0].x1 - 12.0).abs() < 1e-3); // (28-32)*1+16
    }
}
