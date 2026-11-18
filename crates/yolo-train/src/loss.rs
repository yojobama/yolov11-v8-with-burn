// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, sigmoid, softmax};
use yolo_core::decode::make_anchors;
use yolo_core::RawOutput;

#[derive(Clone, Copy, Debug)]
pub struct LossConfig {
    pub box_gain: f64,
    pub cls_gain: f64,
    pub dfl_gain: f64,
    pub topk: usize,
    pub alpha: f64,
    pub beta: f64,
    pub reg_max: usize,
    pub num_classes: usize,
}

impl LossConfig {
    pub fn new(num_classes: usize) -> Self {
        Self { box_gain: 7.5, cls_gain: 0.5, dfl_gain: 1.5, topk: 10, alpha: 0.5, beta: 6.0, reg_max: 16, num_classes }
    }
}

/// Ground truth padded to a fixed number of boxes per image.
pub struct Targets {
    /// `[B, M, 1]` class ids as floats
    pub labels: Tensor<3>,
    /// `[B, M, 4]` xyxy in input pixels
    pub bboxes: Tensor<3>,
    /// `[B, M, 1]` 1 for real boxes, 0 for padding
    pub mask: Tensor<3>,
}

const EPS: f64 = 1e-7;

fn coord(t: &Tensor<3>, i: usize) -> Tensor<3> {
    t.clone().narrow(2, i, 1)
}

/// Complete IoU between broadcastable xyxy coordinate sets (each element `[.., .., 1]`-shaped).
pub fn ciou(b1: [Tensor<3>; 4], b2: [Tensor<3>; 4]) -> Tensor<3> {
    let [b1x1, b1y1, b1x2, b1y2] = b1;
    let [b2x1, b2y1, b2x2, b2y2] = b2;
    let w1 = b1x2.clone() - b1x1.clone();
    let h1 = b1y2.clone() - b1y1.clone() + EPS;
    let w2 = b2x2.clone() - b2x1.clone();
    let h2 = b2y2.clone() - b2y1.clone() + EPS;

    let iw = (b1x2.clone().min_pair(b2x2.clone()) - b1x1.clone().max_pair(b2x1.clone())).clamp_min(0.0);
    let ih = (b1y2.clone().min_pair(b2y2.clone()) - b1y1.clone().max_pair(b2y1.clone())).clamp_min(0.0);
    let inter = iw * ih;
    let union = w1.clone() * h1.clone() + w2.clone() * h2.clone() - inter.clone() + EPS;
    let iou = inter / union;

    let cw = b1x2.clone().max_pair(b2x2.clone()) - b1x1.clone().min_pair(b2x1.clone());
    let ch = b1y2.clone().max_pair(b2y2.clone()) - b1y1.clone().min_pair(b2y1.clone());
    let c2 = cw.powi_scalar(2) + ch.powi_scalar(2) + EPS;
    let rho2 = ((b2x1 + b2x2 - b1x1 - b1x2).powi_scalar(2) + (b2y1 + b2y2 - b1y1 - b1y2).powi_scalar(2)).mul_scalar(0.25);
    let v = (w2 / h2).atan().sub(( w1 / h1).atan()).powi_scalar(2).mul_scalar(4.0 / (std::f64::consts::PI * std::f64::consts::PI));
    let alpha = (v.clone() / (v.clone() - iou.clone() + (1.0 + EPS))).detach();
    iou - (rho2 / c2 + v * alpha)
}

fn coords(t: &Tensor<3>) -> [Tensor<3>; 4] {
    [coord(t, 0), coord(t, 1), coord(t, 2), coord(t, 3)]
}

/// Output of the task-aligned assigner.
pub struct Assigned {
    /// `[B, A, 4]` xyxy in input pixels
    pub bboxes: Tensor<3>,
    /// `[B, A, nc]`
    pub scores: Tensor<3>,
    /// `[B, A, 1]` 0/1
    pub fg: Tensor<3>,
}

/// Task-aligned assignment. All inputs are expected detached.
/// `pd_scores` `[B,A,nc]` (sigmoid), `pd_bboxes` `[B,A,4]` xyxy pixels, `anc_px` `[A,2]`.
pub fn assign(cfg: &LossConfig, pd_scores: Tensor<3>, pd_bboxes: Tensor<3>, anc_px: Tensor<2>, t: &Targets) -> Assigned {
    let [b, a, nc] = pd_scores.dims();
    let m = t.bboxes.dims()[1];
    let device = pd_scores.device();
    let stride_val = 16.0; // Ultralytics uses stride[1]

    // --- candidates whose anchor centre lies inside the (min-size-enlarged) gt box
    let valid_b = t.mask.clone().greater_elem(0.5);
    let [gx1, gy1, gx2, gy2] = coords(&t.bboxes);
    let (gcx, gcy) = ((gx1.clone() + gx2.clone()).mul_scalar(0.5), (gy1.clone() + gy2.clone()).mul_scalar(0.5));
    let (gw, gh) = (gx2 - gx1, gy2 - gy1);
    let fix = |s: Tensor<3>| {
        let small = s.clone().lower_elem(stride_val).bool_and(valid_b.clone());
        s.mask_fill(small, stride_val)
    };
    let (gw, gh) = (fix(gw), fix(gh));
    let (ex1, ey1) = (gcx.clone() - gw.clone().mul_scalar(0.5), gcy.clone() - gh.clone().mul_scalar(0.5));
    let (ex2, ey2) = (gcx + gw.mul_scalar(0.5), gcy + gh.mul_scalar(0.5));
    let anc = anc_px.transpose().unsqueeze_dim::<3>(0); // [1,2,A]
    let ax = anc.clone().narrow(1, 0, 1); // [1,1,A]
    let ay = anc.narrow(1, 1, 1);
    let d1 = ax.clone() - ex1;
    let d2 = ay.clone() - ey1;
    let d3 = ex2 - ax;
    let d4 = ey2 - ay;
    let mn = d1.min_pair(d2).min_pair(d3).min_pair(d4);
    let mask_in_gts = mn.greater_elem(1e-9).float(); // [B,M,A]

    // --- alignment metric
    let mask_gt_in = mask_in_gts.clone() * t.mask.clone();
    let lbl = t.labels.clone().int().clamp_min(0).expand([b, m, a]);
    let bbox_scores = pd_scores.swap_dims(1, 2).gather(1, lbl); // [B,M,A]
    let pdt = pd_bboxes.swap_dims(1, 2); // [B,4,A]
    let pd_c = [pdt.clone().narrow(1, 0, 1), pdt.clone().narrow(1, 1, 1), pdt.clone().narrow(1, 2, 1), pdt.narrow(1, 3, 1)]; // [B,1,A]
    let overlaps = ciou(coords(&t.bboxes), pd_c).clamp_min(0.0) * mask_gt_in.clone();
    let align = (bbox_scores.powf_scalar(cfg.alpha) * overlaps.clone().powf_scalar(cfg.beta)) * mask_gt_in;

    // --- top-k candidates per gt
    let k = cfg.topk.min(a);
    let counts = topk_mask(align.clone(), k); // [B,M,A] of 0/1; invalid gts are zeroed by `t.mask` below
    let mask_pos = counts * mask_in_gts * t.mask.clone();

    // --- resolve anchors assigned to several gts: keep the highest overlap
    let fg_count = mask_pos.clone().sum_dim(1); // [B,1,A]
    let multi = fg_count.greater_elem(1.5).expand([b, m, a]);
    let best = overlaps.clone().argmax(1); // [B,1,A]
    let ar = Tensor::<1, Int>::arange(0..m as i64, &device).reshape([1, m, 1]).expand([b, m, a]);
    let is_max = ar.equal(best.expand([b, m, a])).float();
    let mask_pos = mask_pos.mask_where(multi, is_max);
    let (fg, gt_idx) = mask_pos.clone().max_dim_with_indices(1); // [B,1,A]
    let fg = fg.reshape([b, a]);
    let gt_idx = gt_idx.reshape([b, a]);

    // --- gather targets
    let labels = t.labels.clone().int().reshape([b, m]).gather(1, gt_idx.clone()); // [B,A]
    let bboxes = t.bboxes.clone().gather(1, gt_idx.reshape([b, a, 1]).expand([b, a, 4]));
    let fg3 = fg.reshape([b, a, 1]);
    let scores = labels.clamp_min(0).one_hot::<3>(nc).float() * fg3.clone();

    // --- normalise scores by alignment/overlap
    let am = align * mask_pos.clone();
    let pos_am = am.clone().max_dim(2);
    let pos_ov = (overlaps * mask_pos).max_dim(2);
    let am = am * pos_ov / (pos_am + 1e-9);
    let norm = am.max_dim(1).reshape([b, a, 1]);
    Assigned { bboxes, scores: scores * norm, fg: fg3 }
}

/// 0/1 mask of the `k` largest entries along the last axis. Built from `k` rounds of argmax + masking so it
/// stays on the GPU (Burn's `topk` falls back to a host-side sort, which stalls the whole pipeline every step).
fn topk_mask(mut s: Tensor<3>, k: usize) -> Tensor<3> {
    let [b, m, a] = s.dims();
    let device = s.device();
    let ar = Tensor::<1, Int>::arange(0..a as i64, &device).reshape([1, 1, a]).expand([b, m, a]);
    let mut out = Tensor::<3>::zeros([b, m, a], &device);
    for _ in 0..k {
        let (_, i) = s.clone().max_dim_with_indices(2); // [B,M,1]
        let hit = ar.clone().equal(i.expand([b, m, a]));
        out = out.mask_fill(hit.clone(), 1.0);
        s = s.mask_fill(hit, f32::NEG_INFINITY);
    }
    out
}

/// Decode DFL box distributions to xyxy in grid units. `boxes` `[B,A,4*reg_max]`, `anchors` `[A,2]`.
fn decode_xyxy(boxes: Tensor<3>, reg_max: usize, anchors: Tensor<2>) -> Tensor<3> {
    let [b, a, _] = boxes.dims();
    let device = boxes.device();
    let proj = Tensor::<1>::from_data(TensorData::new((0..reg_max).map(|i| i as f32).collect::<Vec<_>>(), [reg_max]), &device)
        .reshape([1, 1, 1, reg_max]);
    let d = (softmax(boxes.reshape([b, a, 4, reg_max]), 3) * proj).sum_dim(3).reshape([b, a, 4]);
    let anc = anchors.unsqueeze_dim::<3>(0); // [1,A,2]
    let x1y1 = anc.clone() - d.clone().narrow(2, 0, 2);
    let x2y2 = anc + d.narrow(2, 2, 2);
    Tensor::cat(vec![x1y1, x2y2], 2)
}

/// Returns `(total, [box, cls, dfl])`, each gain-weighted. Not multiplied by batch size.
///
/// Uses the fused kernels of `yolo_kernels::detection_loss` (8 kernels forward, 1 backward); `YOLO_FUSED_LOSS=0`
/// selects [`detection_loss_reference`] (the same computation as ~300 tensor ops).
pub fn detection_loss(cfg: &LossConfig, raw: &RawOutput, strides: &[usize], t: &Targets) -> (Tensor<1>, [Tensor<1>; 3]) {
    if std::env::var_os("YOLO_FUSED_LOSS").is_some_and(|v| v == "0") {
        return detection_loss_reference(cfg, raw, strides, t);
    }
    detection_loss_fused(cfg, raw, strides, t)
}

/// [`detection_loss`] with the fused kernels.
pub fn detection_loss_fused(cfg: &LossConfig, raw: &RawOutput, strides: &[usize], t: &Targets) -> (Tensor<1>, [Tensor<1>; 3]) {
    let device = raw.boxes.device();
    let mut table = Vec::new();
    for (hw, &s) in raw.feat_hw.iter().zip(strides) {
        for y in 0..hw[0] {
            for x in 0..hw[1] {
                table.extend_from_slice(&[x as f32 + 0.5, y as f32 + 0.5, s as f32]);
            }
        }
    }
    let a = table.len() / 3;
    let anchors = Tensor::<2>::from_data(TensorData::new(table, [a, 3]), &device);
    let [b, m, _] = t.labels.dims();
    let items = yolo_kernels::detection_loss(
        raw.boxes.clone(),
        raw.scores.clone(),
        anchors,
        t.labels.clone().reshape([b, m]),
        t.bboxes.clone(),
        t.mask.clone().reshape([b, m]),
        cfg.topk as u32,
        cfg.alpha as f32,
        cfg.beta as f32,
        [cfg.box_gain as f32, cfg.cls_gain as f32, cfg.dfl_gain as f32],
    );
    let item = |i: usize| items.clone().narrow(0, i, 1);
    (items.clone().sum(), [item(0), item(1), item(2)])
}

/// [`detection_loss`] as plain tensor ops (the reference for the fused kernels).
pub fn detection_loss_reference(cfg: &LossConfig, raw: &RawOutput, strides: &[usize], t: &Targets) -> (Tensor<1>, [Tensor<1>; 3]) {
    let device = raw.boxes.device();
    let [b, _, a] = raw.boxes.dims();
    let pred_distri = raw.boxes.clone().swap_dims(1, 2); // [B,A,64]
    let pred_scores = raw.scores.clone().swap_dims(1, 2); // [B,A,nc]
    let (anchors, stride) = make_anchors(&raw.feat_hw, strides, &device);
    let stride3 = stride.clone().unsqueeze_dim::<3>(0); // [1,A,1]

    let pred_bboxes = decode_xyxy(pred_distri.clone(), cfg.reg_max, anchors.clone()); // grid units
    let asg = assign(
        cfg,
        sigmoid(pred_scores.clone()).detach(),
        (pred_bboxes.clone() * stride3.clone()).detach(),
        (anchors.clone() * stride.clone()).detach(),
        t,
    );

    let tss = asg.scores.clone().sum().clamp_min(1.0); // [1]

    // classification: BCE with logits
    let x = pred_scores;
    let bce = x.clone().clamp_min(0.0) - x.clone() * asg.scores.clone() + (x.abs().neg().exp() + 1.0).log();
    let cls = bce.sum() / tss.clone();

    // box: CIoU on assigned anchors (weights are zero elsewhere)
    let tb = asg.bboxes / stride3;
    let weight = asg.scores.sum_dim(2); // [B,A,1]
    let iou = ciou(coords(&pred_bboxes), coords(&tb));
    let box_l = ((iou.neg() + 1.0) * weight.clone()).sum() / tss.clone();

    // DFL
    let anc = anchors.unsqueeze_dim::<3>(0);
    let (ax, ay) = (anc.clone().narrow(2, 0, 1), anc.narrow(2, 1, 1));
    let ltrb = Tensor::cat(vec![ax.clone() - coord(&tb, 0), ay.clone() - coord(&tb, 1), coord(&tb, 2) - ax, coord(&tb, 3) - ay], 2)
        .clamp(0.0, cfg.reg_max as f64 - 1.0 - 0.01)
        .detach();
    let tl = ltrb.clone().int();
    let tr = tl.clone() + 1;
    let wl = tr.clone().float() - ltrb;
    let wr = wl.clone().neg() + 1.0;
    let logp = log_softmax(pred_distri.reshape([b, a, 4, cfg.reg_max]), 3);
    let gl = logp.clone().gather(3, tl.unsqueeze_dim::<4>(3)).reshape([b, a, 4]);
    let gr = logp.gather(3, tr.unsqueeze_dim::<4>(3)).reshape([b, a, 4]);
    let dfl_per = (gl * wl + gr * wr).neg().mean_dim(2); // [B,A,1]
    let dfl = (dfl_per * weight).sum() / tss;

    let (box_l, cls, dfl) = (box_l.mul_scalar(cfg.box_gain), cls.mul_scalar(cfg.cls_gain), dfl.mul_scalar(cfg.dfl_gain));
    (box_l.clone() + cls.clone() + dfl.clone(), [box_l, cls, dfl])
}
