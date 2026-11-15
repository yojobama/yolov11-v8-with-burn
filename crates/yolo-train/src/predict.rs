// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::eval::{detect, images_tensor};
use anyhow::{Context, Result};
use burn::prelude::*;
use image::{Rgb, RgbImage};
use std::path::Path;
use yolo_core::Yolo;
use yolo_data::dataset::letterbox_image;
use yolo_eval::Detection;
use yolo_eval::nms::NmsParams;

/// Run detection on one image file; boxes are returned in the original image's pixel frame.
pub fn predict_image(yolo: &Yolo, path: &Path, imgsz: usize, p: &NmsParams, device: &Device) -> Result<(RgbImage, Vec<Detection>)> {
    let img = image::open(path).with_context(|| format!("opening {}", path.display()))?.to_rgb8();
    let (canvas, r, (px, py)) = letterbox_image(&img, imgsz);
    let mut data = vec![0f32; 3 * imgsz * imgsz];
    for (x, y, pix) in canvas.enumerate_pixels() {
        let o = y as usize * imgsz + x as usize;
        for c in 0..3 {
            data[c * imgsz * imgsz + o] = pix.0[c] as f32 / 255.0;
        }
    }
    let dets = detect(yolo, images_tensor(data, 1, imgsz, device), p).remove(0);
    let (w, h) = (img.width() as f32, img.height() as f32);
    let dets = dets
        .into_iter()
        .map(|d| Detection {
            x1: ((d.x1 - px as f32) / r).clamp(0.0, w),
            y1: ((d.y1 - py as f32) / r).clamp(0.0, h),
            x2: ((d.x2 - px as f32) / r).clamp(0.0, w),
            y2: ((d.y2 - py as f32) / r).clamp(0.0, h),
            ..d
        })
        .collect();
    Ok((img, dets))
}

const PALETTE: [[u8; 3]; 6] = [[255, 56, 56], [56, 200, 80], [56, 120, 255], [255, 178, 29], [168, 56, 255], [29, 220, 220]];

/// Draw 2px class-coloured rectangles (no text rendering, to avoid font dependencies).
pub fn draw(img: &mut RgbImage, dets: &[Detection]) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    for d in dets {
        let col = Rgb(PALETTE[d.cls % PALETTE.len()]);
        let (x1, y1, x2, y2) = (d.x1 as i32, d.y1 as i32, (d.x2 as i32).min(w - 1), (d.y2 as i32).min(h - 1));
        for t in 0..2 {
            for x in x1..=x2 {
                for y in [y1 + t, y2 - t] {
                    if (0..w).contains(&x) && (0..h).contains(&y) {
                        img.put_pixel(x as u32, y as u32, col);
                    }
                }
            }
            for y in y1..=y2 {
                for x in [x1 + t, x2 - t] {
                    if (0..w).contains(&x) && (0..h).contains(&y) {
                        img.put_pixel(x as u32, y as u32, col);
                    }
                }
            }
        }
    }
}
