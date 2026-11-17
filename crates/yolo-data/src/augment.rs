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
        crate::dataset::paste(&mut canvas, &s.img, ox as i64, oy as i64);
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
        crate::dataset::paste(&mut canvas, &im.img, px, py);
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
    let (sw, sh) = (src.img.width() as usize, src.img.height() as usize);
    let inv = 1.0 / scale;
    // Scale + translate only, so a source column (and its blend weight) depends on the output column alone:
    // compute them once, then blend rows with 10-bit fixed-point weights (this loop is the loader's hot spot).
    const ONE: u32 = 1 << 10;
    let cols: Vec<(u32, u32)> = (0..s)
        .map(|x| {
            let sx = (x as f32 + 0.5 - tx) * inv + c;
            if sx < 0.0 || sx >= (sw - 1) as f32 {
                (u32::MAX, 0)
            } else {
                let x0 = sx as u32; // sx >= 0, so truncation is floor
                (x0 * 3, ((sx - x0 as f32) * ONE as f32 + 0.5) as u32)
            }
        })
        .collect();
    let sbuf: &[u8] = src.img.as_raw();
    let obuf: &mut [u8] = &mut out;
    let row = sw * 3;
    for y in 0..s {
        let sy = (y as f32 + 0.5 - ty) * inv + c;
        if sy < 0.0 || sy >= (sh - 1) as f32 {
            continue;
        }
        let y0 = sy as usize;
        let wy = ((sy - y0 as f32) * ONE as f32 + 0.5) as u32;
        let (r0, r1) = (&sbuf[y0 * row..(y0 + 1) * row], &sbuf[(y0 + 1) * row..(y0 + 2) * row]);
        let orow = &mut obuf[y * s * 3..(y + 1) * s * 3];
        for (o, &(i0, wx)) in orow.as_chunks_mut::<3>().0.iter_mut().zip(&cols) {
            if i0 == u32::MAX {
                continue;
            }
            let i0 = i0 as usize;
            for k in 0..3 {
                let (a, b) = (r0[i0 + k] as u32, r0[i0 + 3 + k] as u32);
                let (cc, d) = (r1[i0 + k] as u32, r1[i0 + 3 + k] as u32);
                let top = a * (ONE - wx) + b * wx;
                let bot = cc * (ONE - wx) + d * wx;
                o[k] = ((top * (ONE - wy) + bot * wy + ONE * ONE / 2) >> 20) as u8;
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
    // reciprocals of 0..=255 replace the per-pixel divisions of the RGB -> HSV conversion
    let mut recip = [0f32; 256];
    for (i, r) in recip.iter_mut().enumerate().skip(1) {
        *r = 1.0 / i as f32;
    }
    for px in img.as_mut().as_chunks_mut::<3>().0 {
        let (h, s, v) = rgb_to_hsv_lut([px[0], px[1], px[2]], &recip);
        // h in [0, 1) and |gh| < 1, so one wrap is enough (cheaper than rem_euclid)
        let mut h = h + gh;
        if h < 0.0 {
            h += 1.0;
        } else if h >= 1.0 {
            h -= 1.0;
        }
        px.copy_from_slice(&hsv_to_rgb(h, (s * gs).clamp(0.0, 1.0), (v * gv).clamp(0.0, 1.0)));
    }
}

/// [`rgb_to_hsv`] with divisions by integer channel values replaced by `recip` lookups.
fn rgb_to_hsv_lut(c: [u8; 3], recip: &[f32; 256]) -> (f32, f32, f32) {
    let (r, g, b) = (c[0] as i32, c[1] as i32, c[2] as i32);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let rd = recip[d as usize];
    let h = if d == 0 {
        0.0
    } else if mx == r {
        let x = (g - b) as f32 * rd; // in [-1, 1]
        (if x < 0.0 { x + 6.0 } else { x }) * (1.0 / 6.0)
    } else if mx == g {
        ((b - r) as f32 * rd + 2.0) * (1.0 / 6.0)
    } else {
        ((r - g) as f32 * rd + 4.0) * (1.0 / 6.0)
    };
    (h, d as f32 * recip[mx as usize], mx as f32 * (1.0 / 255.0))
}

#[cfg_attr(not(test), allow(dead_code))]
fn rgb_to_hsv(c: [u8; 3]) -> (f32, f32, f32) {
    let (r, g, b) = (c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let h = if d == 0.0 {
        0.0
    } else if mx == r {
        let x = (g - b) / d; // in [-1, 1]
        (if x < 0.0 { x + 6.0 } else { x }) / 6.0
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
    let (r, g, b) = match i as i32 {
        0 | 6 => (v, t, p), // 6: h*6 rounded up to 6.0 for h just below 1
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    // r, g, b are in [0, 1]: +0.5 and truncate rounds half up
    [(r * 255.0 + 0.5) as u8, (g * 255.0 + 0.5) as u8, (b * 255.0 + 0.5) as u8]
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

    /// The previous straightforward implementation (image-crate pixel access, libm rounding), kept as a reference.
    fn affine_reference(src: &RgbImage, s: usize, scale: f32, tx: f32, ty: f32) -> RgbImage {
        let c = s as f32;
        let mut out = RgbImage::from_pixel(s as u32, s as u32, Rgb([114; 3]));
        let (sw, sh) = (src.width() as f32, src.height() as f32);
        for y in 0..s as u32 {
            for x in 0..s as u32 {
                let sx = (x as f32 + 0.5 - tx) / scale + c;
                let sy = (y as f32 + 0.5 - ty) / scale + c;
                if sx >= 0.0 && sy >= 0.0 && sx < sw - 1.0 && sy < sh - 1.0 {
                    let (x0, y0) = (sx.floor() as u32, sy.floor() as u32);
                    let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
                    let p = |xx: u32, yy: u32| src.get_pixel(xx, yy).0;
                    let (a, b, cc, d) = (p(x0, y0), p(x0 + 1, y0), p(x0, y0 + 1), p(x0 + 1, y0 + 1));
                    let mut o = [0u8; 3];
                    for i in 0..3 {
                        let top = a[i] as f32 * (1.0 - fx) + b[i] as f32 * fx;
                        let bot = cc[i] as f32 * (1.0 - fx) + d[i] as f32 * fx;
                        o[i] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
                    }
                    out.put_pixel(x, y, Rgb(o));
                }
            }
        }
        out
    }

    #[test]
    fn fast_affine_matches_reference_within_one_level() {
        let mut rng = Rng::new(7);
        let src = RgbImage::from_fn(96, 96, |x, y| Rgb([(x * 7 + y * 3) as u8, (x * y) as u8, (255 - x * 2) as u8]));
        for _ in 0..20 {
            let cfg = AugmentConfig::default();
            let mut r2 = rng.clone();
            let o = affine(Sample { img: src.clone(), labels: vec![] }, 48, &cfg, &mut rng);
            // replay the same random draws for the reference
            let scale = r2.range(1.0 - cfg.scale, 1.0 + cfg.scale);
            let tx = r2.range(0.5 - cfg.translate, 0.5 + cfg.translate) * 48.0;
            let ty = r2.range(0.5 - cfg.translate, 0.5 + cfg.translate) * 48.0;
            let r = affine_reference(&src, 48, scale, tx, ty);
            for (a, b) in o.img.as_raw().iter().zip(r.as_raw()) {
                assert!((*a as i32 - *b as i32).abs() <= 1, "fast {a} vs reference {b}");
            }
        }
    }

    #[test]
    fn hsv_lut_matches_division_form() {
        let mut recip = [0f32; 256];
        for (i, r) in recip.iter_mut().enumerate().skip(1) {
            *r = 1.0 / i as f32;
        }
        let mut rng = Rng::new(3);
        for _ in 0..20000 {
            let c = [rng.below(256) as u8, rng.below(256) as u8, rng.below(256) as u8];
            let (a, b) = (rgb_to_hsv(c), rgb_to_hsv_lut(c, &recip));
            assert!((a.0 - b.0).abs() < 1e-5 && (a.1 - b.1).abs() < 1e-5 && (a.2 - b.2).abs() < 1e-5, "{c:?}: {a:?} vs {b:?}");
        }
    }

    #[test]
    fn hsv_to_rgb_wraps_hue_six() {
        // h*6 == 6.0 must behave like h == 0 (red), not like the last sector
        assert_eq!(hsv_to_rgb(0.99999999, 1.0, 1.0), hsv_to_rgb(0.0, 1.0, 1.0));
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
