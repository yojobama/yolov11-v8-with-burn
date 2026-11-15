// SPDX-License-Identifier: AGPL-3.0-or-later
//! Pure-Rust post-processing and metrics for YOLO detectors: NMS and COCO-style mAP.

pub mod metrics;
pub mod nms;

/// A detection in xyxy pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub conf: f32,
    pub cls: usize,
}

/// A ground-truth box in xyxy pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GtBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub cls: usize,
}

/// IoU of two xyxy boxes.
pub fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let ua = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0) + (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0) - inter;
    inter / (ua + 1e-7)
}
