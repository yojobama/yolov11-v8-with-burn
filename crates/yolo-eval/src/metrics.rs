// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::{Detection, GtBox, iou};

pub const IOU_THRESHOLDS: [f32; 10] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub map50: f64,
    pub map50_95: f64,
    pub precision: f64,
    pub recall: f64,
    /// Per-class (class id, AP50, AP50-95), only for classes with ground truth.
    pub per_class: Vec<(usize, f64, f64)>,
}

struct Pred {
    conf: f32,
    cls: usize,
    tp: [bool; 10],
}

/// Accumulates matches over a dataset and computes COCO-style mAP (101-point interpolation).
#[derive(Default)]
pub struct MapAccumulator {
    preds: Vec<Pred>,
    gt_per_class: Vec<usize>,
}

impl MapAccumulator {
    pub fn new(nc: usize) -> Self {
        Self { preds: Vec::new(), gt_per_class: vec![0; nc] }
    }

    /// Add one image worth of detections and ground truth.
    pub fn update(&mut self, dets: &[Detection], gts: &[GtBox]) {
        for g in gts {
            if g.cls >= self.gt_per_class.len() {
                self.gt_per_class.resize(g.cls + 1, 0);
            }
            self.gt_per_class[g.cls] += 1;
        }
        let mut tps = vec![[false; 10]; dets.len()];
        // IoU for same-class (gt, det) pairs; `dets` must be ordered by descending confidence.
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new(); // (iou, gt, det)
        for (di, d) in dets.iter().enumerate() {
            for (gi, g) in gts.iter().enumerate() {
                if d.cls == g.cls {
                    pairs.push((iou([d.x1, d.y1, d.x2, d.y2], [g.x1, g.y1, g.x2, g.y2]), gi, di));
                }
            }
        }
        // Same matching rule as Ultralytics: per IoU threshold, each detection keeps its best-IoU gt, then
        // each gt keeps the lowest-index (highest-confidence) detection among those. Not a global greedy match.
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (ti, &thr) in IOU_THRESHOLDS.iter().enumerate() {
            let mut best_for_det: Vec<Option<usize>> = vec![None; dets.len()]; // det -> gt
            for &(v, gi, di) in &pairs {
                if v >= thr && best_for_det[di].is_none() {
                    best_for_det[di] = Some(gi);
                }
            }
            let mut gt_taken = vec![false; gts.len()];
            for (di, g) in best_for_det.iter().enumerate() {
                if let Some(gi) = *g
                    && !gt_taken[gi]
                {
                    gt_taken[gi] = true;
                    tps[di][ti] = true;
                }
            }
        }
        for (d, tp) in dets.iter().zip(tps) {
            self.preds.push(Pred { conf: d.conf, cls: d.cls, tp });
        }
    }

    pub fn compute(&self) -> Metrics {
        let nc = self.gt_per_class.len();
        let mut per_class = Vec::new();
        let (mut sum50, mut sum_all, mut classes) = (0.0, 0.0, 0usize);
        let (mut p_sum, mut r_sum) = (0.0, 0.0);
        for c in 0..nc {
            let n_gt = self.gt_per_class[c];
            if n_gt == 0 {
                continue;
            }
            let mut ps: Vec<&Pred> = self.preds.iter().filter(|p| p.cls == c).collect();
            ps.sort_by(|a, b| b.conf.partial_cmp(&a.conf).unwrap_or(std::cmp::Ordering::Equal));
            let mut aps = [0.0f64; 10];
            if !ps.is_empty() {
                for (ti, ap) in aps.iter_mut().enumerate() {
                    let (mut tp_c, mut fp_c) = (0.0f64, 0.0f64);
                    let mut recall = Vec::with_capacity(ps.len());
                    let mut precision = Vec::with_capacity(ps.len());
                    for p in &ps {
                        if p.tp[ti] {
                            tp_c += 1.0;
                        } else {
                            fp_c += 1.0;
                        }
                        recall.push(tp_c / (n_gt as f64 + 1e-16));
                        precision.push(tp_c / (tp_c + fp_c));
                    }
                    if ti == 0 {
                        p_sum += *precision.last().unwrap();
                        r_sum += *recall.last().unwrap();
                    }
                    *ap = compute_ap(&recall, &precision);
                }
            }
            let ap50 = aps[0];
            let ap_all = aps.iter().sum::<f64>() / 10.0;
            sum50 += ap50;
            sum_all += ap_all;
            classes += 1;
            per_class.push((c, ap50, ap_all));
        }
        let k = classes.max(1) as f64;
        Metrics { map50: sum50 / k, map50_95: sum_all / k, precision: p_sum / k, recall: r_sum / k, per_class }
    }
}

/// 101-point interpolated area under the precision-recall curve.
fn compute_ap(recall: &[f64], precision: &[f64]) -> f64 {
    let mut mrec = vec![0.0];
    mrec.extend_from_slice(recall);
    mrec.push(1.0);
    let mut mpre = vec![1.0];
    mpre.extend_from_slice(precision);
    mpre.push(0.0);
    for i in (0..mpre.len() - 1).rev() {
        mpre[i] = mpre[i].max(mpre[i + 1]);
    }
    let xs: Vec<f64> = (0..101).map(|i| i as f64 / 100.0).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| interp(x, &mrec, &mpre)).collect();
    xs.windows(2).zip(ys.windows(2)).map(|(x, y)| (x[1] - x[0]) * (y[0] + y[1]) / 2.0).sum()
}

fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    let i = xp.partition_point(|&v| v <= x);
    let (x0, x1, y0, y1) = (xp[i - 1], xp[i], fp[i - 1], fp[i]);
    if x1 == x0 { y1 } else { y0 + (y1 - y0) * (x - x0) / (x1 - x0) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(x1: f32, y1: f32, x2: f32, y2: f32, conf: f32, cls: usize) -> Detection {
        Detection { x1, y1, x2, y2, conf, cls }
    }
    fn g(x1: f32, y1: f32, x2: f32, y2: f32, cls: usize) -> GtBox {
        GtBox { x1, y1, x2, y2, cls }
    }

    #[test]
    fn perfect_detections_give_map_one() {
        let mut acc = MapAccumulator::new(2);
        acc.update(&[d(0., 0., 10., 10., 0.9, 0), d(20., 20., 40., 40., 0.8, 1)], &[g(0., 0., 10., 10., 0), g(20., 20., 40., 40., 1)]);
        let m = acc.compute();
        // 101-point interpolation tops out at 0.995, as in Ultralytics.
        assert!((m.map50 - 0.995).abs() < 1e-6, "{m:?}");
        assert!((m.map50_95 - 0.995).abs() < 1e-6);
    }

    #[test]
    fn no_detections_give_zero() {
        let mut acc = MapAccumulator::new(1);
        acc.update(&[], &[g(0., 0., 10., 10., 0)]);
        assert_eq!(acc.compute().map50, 0.0);
    }

    #[test]
    fn false_positive_lowers_precision_not_recall() {
        let mut acc = MapAccumulator::new(1);
        // high-confidence false positive ranked above the true positive
        acc.update(&[d(50., 50., 60., 60., 0.95, 0), d(0., 0., 10., 10., 0.5, 0)], &[g(0., 0., 10., 10., 0)]);
        let m = acc.compute();
        assert!((m.recall - 1.0).abs() < 1e-6);
        assert!((m.map50 - 0.5).abs() < 0.02, "{m:?}");
    }

    #[test]
    fn matching_follows_ultralytics_not_global_greedy() {
        // det0 (conf high) overlaps gt0 best; det1 overlaps gt0 (0.8) and gt1 (0.7). Ultralytics gives det1 its
        // best gt (gt0), then gt0 keeps det0, so det1 is NOT matched to gt1.
        let gts = [g(0., 0., 10., 10., 0), g(0., 6., 10., 16., 0)];
        let dets = [d(0., 0., 10., 10., 0.9, 0), d(0., 2., 10., 12., 0.8, 0)];
        let mut acc = MapAccumulator::new(1);
        acc.update(&dets, &gts);
        assert!(acc.preds[0].tp[0]);
        assert!(!acc.preds[1].tp[0]);
    }

    #[test]
    fn loose_box_only_counts_at_low_iou() {
        let mut acc = MapAccumulator::new(1);
        acc.update(&[d(0., 0., 10., 7., 0.9, 0)], &[g(0., 0., 10., 10., 0)]); // IoU 0.7
        let m = acc.compute();
        assert!((m.map50 - 0.995).abs() < 1e-6);
        assert!(m.map50_95 < 0.6 && m.map50_95 > 0.4, "{m:?}");
    }
}
