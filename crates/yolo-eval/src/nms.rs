// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::{Detection, iou};

#[derive(Clone, Copy, Debug)]
pub struct NmsParams {
    pub conf_thres: f32,
    pub iou_thres: f32,
    pub max_det: usize,
    /// Allow several classes per anchor (used for validation).
    pub multi_label: bool,
    /// Suppress across classes.
    pub agnostic: bool,
    /// Cap on boxes entering NMS (highest confidence kept).
    pub max_nms: usize,
}

impl Default for NmsParams {
    fn default() -> Self {
        Self { conf_thres: 0.25, iou_thres: 0.7, max_det: 300, multi_label: false, agnostic: false, max_nms: 30_000 }
    }
}

/// Non-maximum suppression over decoded predictions.
///
/// `pred` is `[4 + nc, n]` row-major: rows 0..4 are xywh (centre) boxes, the rest class scores.
pub fn non_max_suppression(pred: &[f32], nc: usize, n: usize, p: &NmsParams) -> Vec<Detection> {
    assert_eq!(pred.len(), (4 + nc) * n, "prediction buffer has the wrong size");
    let at = |row: usize, i: usize| pred[row * n + i];
    let mut cand: Vec<Detection> = Vec::new();
    for i in 0..n {
        let (cx, cy, w, h) = (at(0, i), at(1, i), at(2, i), at(3, i));
        let (x1, y1, x2, y2) = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0);
        if p.multi_label {
            for c in 0..nc {
                let s = at(4 + c, i);
                if s > p.conf_thres {
                    cand.push(Detection { x1, y1, x2, y2, conf: s, cls: c });
                }
            }
        } else {
            let (mut best, mut bc) = (f32::MIN, 0);
            for c in 0..nc {
                let s = at(4 + c, i);
                if s > best {
                    best = s;
                    bc = c;
                }
            }
            if best > p.conf_thres {
                cand.push(Detection { x1, y1, x2, y2, conf: best, cls: bc });
            }
        }
    }
    cand.sort_by(|a, b| b.conf.partial_cmp(&a.conf).unwrap_or(std::cmp::Ordering::Equal));
    cand.truncate(p.max_nms);

    let mut keep: Vec<Detection> = Vec::new();
    'outer: for d in cand {
        for k in &keep {
            if (p.agnostic || k.cls == d.cls) && iou([k.x1, k.y1, k.x2, k.y2], [d.x1, d.y1, d.x2, d.y2]) > p.iou_thres {
                continue 'outer;
            }
        }
        keep.push(d);
        if keep.len() >= p.max_det {
            break;
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pred(boxes: &[([f32; 4], &[f32])], nc: usize) -> (Vec<f32>, usize) {
        let n = boxes.len();
        let mut v = vec![0.0; (4 + nc) * n];
        for (i, (b, s)) in boxes.iter().enumerate() {
            for r in 0..4 {
                v[r * n + i] = b[r];
            }
            for c in 0..nc {
                v[(4 + c) * n + i] = s[c];
            }
        }
        (v, n)
    }

    #[test]
    fn suppresses_overlaps_same_class() {
        let (v, n) = pred(&[([50., 50., 40., 40.], &[0.9, 0.0]), ([52., 50., 40., 40.], &[0.8, 0.0]), ([200., 200., 20., 20.], &[0.0, 0.7])], 2);
        let r = non_max_suppression(&v, 2, n, &NmsParams::default());
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].cls, 0);
        assert_eq!(r[1].cls, 1);
    }

    #[test]
    fn different_classes_survive_unless_agnostic() {
        let (v, n) = pred(&[([50., 50., 40., 40.], &[0.9, 0.0]), ([50., 50., 40., 40.], &[0.0, 0.8])], 2);
        assert_eq!(non_max_suppression(&v, 2, n, &NmsParams::default()).len(), 2);
        let p = NmsParams { agnostic: true, ..Default::default() };
        assert_eq!(non_max_suppression(&v, 2, n, &p).len(), 1);
    }

    #[test]
    fn respects_conf_and_max_det() {
        let (v, n) = pred(&[([10., 10., 5., 5.], &[0.1]), ([100., 100., 5., 5.], &[0.9]), ([200., 200., 5., 5.], &[0.8])], 1);
        assert_eq!(non_max_suppression(&v, 1, n, &NmsParams::default()).len(), 2);
        let p = NmsParams { max_det: 1, ..Default::default() };
        assert_eq!(non_max_suppression(&v, 1, n, &p).len(), 1);
    }

    #[test]
    fn multi_label_emits_each_class() {
        let (v, n) = pred(&[([50., 50., 40., 40.], &[0.6, 0.7])], 2);
        let p = NmsParams { multi_label: true, ..Default::default() };
        assert_eq!(non_max_suppression(&v, 2, n, &p).len(), 2);
        assert_eq!(non_max_suppression(&v, 2, n, &NmsParams::default()).len(), 1);
    }
}
