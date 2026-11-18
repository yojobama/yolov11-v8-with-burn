// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fused YOLO detection loss: the task-aligned assigner and the box (CIoU), class (BCE) and DFL losses in seven
//! kernels, plus one kernel for the gradient. The tensor-op version in `yolo-train` (`detection_loss_reference`)
//! launches ~300 small kernels per step; this computes the same values (to f32 rounding).
//!
//! Layouts: `boxes` `[B, 4*R, A]` (DFL logits, side-major), `scores` `[B, nc, A]` (logits), `anchors` `[A, 3]` =
//! (x, y) in grid units and the stride, `labels` / `mask` `[B, M]`, `bboxes` `[B, M, 4]` xyxy in pixels.
//! `assigned` `[B, A, 6]` = (target score, label, target box xyxy in grid units) per anchor, kept for the backward.
use burn::backend::cubecl::dtype_to_storage_type;
use burn::backend::TensorMetadata;
use burn::tensor::{DType, Shape};
use burn_cubecl::cubecl;
use burn_cubecl::{kernel::into_contiguous, ops::numeric::empty_device_dtype, tensor::CubeTensor};
use cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

/// Threads per workgroup of the per-(image, gt) and final reductions.
const RED: u32 = 256;
/// Ultralytics enlarges ground-truth boxes smaller than this (its `stride[1]`) for the anchor-in-box test.
const MIN_GT: f64 = 16.0;

/// Softmax statistics of one side's DFL logits: `(max, sum of exp(x - max), expectation in bins)`.
#[cube]
fn side_stats<A: Float, F: Float>(boxes: &LinearView<'_, A>, base: usize, stride: usize, r: u32) -> (F, F, F) {
    let mut mx = F::cast_from(boxes.read(base));
    for j in 1..r {
        mx = F::max(mx, F::cast_from(boxes.read(base + (j as usize) * stride)));
    }
    let mut s = F::new(0.0);
    let mut e = F::new(0.0);
    for j in 0..r {
        let p = F::exp(F::cast_from(boxes.read(base + (j as usize) * stride)) - mx);
        s += p;
        e += p * F::cast_from(j);
    }
    (mx, s, e / s)
}

/// Complete IoU of box 1 against box 2 (xyxy), as `yolo_train::loss::ciou`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn ciou<F: Float>(x1: F, y1: F, x2: F, y2: F, bx1: F, by1: F, bx2: F, by2: F) -> F {
    let eps = F::new(1e-7);
    let w1 = x2 - x1;
    let h1 = y2 - y1 + eps;
    let w2 = bx2 - bx1;
    let h2 = by2 - by1 + eps;
    let iw = F::max(F::min(x2, bx2) - F::max(x1, bx1), F::new(0.0));
    let ih = F::max(F::min(y2, by2) - F::max(y1, by1), F::new(0.0));
    let inter = iw * ih;
    let union = w1 * h1 + w2 * h2 - inter + eps;
    let iou = inter / union;
    let cw = F::max(x2, bx2) - F::min(x1, bx1);
    let ch = F::max(y2, by2) - F::min(y1, by1);
    let c2 = cw * cw + ch * ch + eps;
    let px = bx1 + bx2 - x1 - x2;
    let py = by1 + by2 - y1 - y2;
    let rho2 = (px * px + py * py) * F::new(0.25);
    let da = F::atan(w2 / h2) - F::atan(w1 / h1);
    let v = da * da * F::new(4.0 / (std::f64::consts::PI * std::f64::consts::PI));
    let alpha = v / (v - iou + F::new(1.0 + 1e-7));
    iou - (rho2 / c2 + v * alpha)
}

/// Gradient of [`ciou`] with respect to box 1 (`alpha` treated as a constant, as in the reference).
#[cube]
#[allow(clippy::too_many_arguments)]
fn ciou_grad<F: Float>(x1: F, y1: F, x2: F, y2: F, bx1: F, by1: F, bx2: F, by2: F) -> (F, F, F, F) {
    let eps = F::new(1e-7);
    let zero = F::new(0.0);
    let one = F::new(1.0);
    let w1 = x2 - x1;
    let h1 = y2 - y1 + eps;
    let w2 = bx2 - bx1;
    let h2 = by2 - by1 + eps;
    let iw_raw = F::min(x2, bx2) - F::max(x1, bx1);
    let ih_raw = F::min(y2, by2) - F::max(y1, by1);
    let iw = F::max(iw_raw, zero);
    let ih = F::max(ih_raw, zero);
    let inter = iw * ih;
    let union = w1 * h1 + w2 * h2 - inter + eps;
    let iou = inter / union;
    let cw = F::max(x2, bx2) - F::min(x1, bx1);
    let ch = F::max(y2, by2) - F::min(y1, by1);
    let c2 = cw * cw + ch * ch + eps;
    let px = bx1 + bx2 - x1 - x2;
    let py = by1 + by2 - y1 - y2;
    let rho2 = (px * px + py * py) * F::new(0.25);
    let k = F::new(4.0 / (std::f64::consts::PI * std::f64::consts::PI));
    let t = w1 / h1;
    let da = F::atan(w2 / h2) - F::atan(t);
    let v = k * da * da;
    let alpha = v / (v - iou + F::new(1.0 + 1e-7));

    // intersection: d iw / d x1 = -[x1 > bx1], d iw / d x2 = [x2 < bx2] (when the overlap is positive)
    let mut diw_x1 = zero;
    let mut diw_x2 = zero;
    if iw_raw > zero {
        if x1 > bx1 {
            diw_x1 = -one;
        }
        if x2 < bx2 {
            diw_x2 = one;
        }
    }
    let mut dih_y1 = zero;
    let mut dih_y2 = zero;
    if ih_raw > zero {
        if y1 > by1 {
            dih_y1 = -one;
        }
        if y2 < by2 {
            dih_y2 = one;
        }
    }
    let di_x1 = ih * diw_x1;
    let di_x2 = ih * diw_x2;
    let di_y1 = iw * dih_y1;
    let di_y2 = iw * dih_y2;
    // union = w1 h1 + ... - inter
    let diou_x1 = (di_x1 - iou * (-h1 - di_x1)) / union;
    let diou_x2 = (di_x2 - iou * (h1 - di_x2)) / union;
    let diou_y1 = (di_y1 - iou * (-w1 - di_y1)) / union;
    let diou_y2 = (di_y2 - iou * (w1 - di_y2)) / union;

    // enclosing box diagonal
    let mut dcw_x1 = zero;
    if x1 < bx1 {
        dcw_x1 = -one;
    }
    let mut dcw_x2 = zero;
    if x2 > bx2 {
        dcw_x2 = one;
    }
    let mut dch_y1 = zero;
    if y1 < by1 {
        dch_y1 = -one;
    }
    let mut dch_y2 = zero;
    if y2 > by2 {
        dch_y2 = one;
    }
    let r = rho2 / (c2 * c2);
    let two = F::new(2.0);
    // d(rho2 / c2) = drho2 / c2 - rho2 dc2 / c2^2, with drho2/dx1 = drho2/dx2 = -px/2
    let dp_x1 = -px * F::new(0.5) / c2 - r * two * cw * dcw_x1;
    let dp_x2 = -px * F::new(0.5) / c2 - r * two * cw * dcw_x2;
    let dp_y1 = -py * F::new(0.5) / c2 - r * two * ch * dch_y1;
    let dp_y2 = -py * F::new(0.5) / c2 - r * two * ch * dch_y2;

    // aspect term: v = k (atan(w2/h2) - atan(w1/h1))^2
    let q = -two * k * da / (one + t * t);
    let dv_x1 = -q / h1;
    let dv_x2 = q / h1;
    let dv_y1 = q * w1 / (h1 * h1);
    let dv_y2 = -q * w1 / (h1 * h1);

    (
        diou_x1 - dp_x1 - alpha * dv_x1,
        diou_y1 - dp_y1 - alpha * dv_y1,
        diou_x2 - dp_x2 - alpha * dv_x2,
        diou_y2 - dp_y2 - alpha * dv_y2,
    )
}

/// Whether the anchor centre (pixels) lies inside the ground-truth box enlarged to at least `MIN_GT` pixels.
#[cube]
#[allow(clippy::too_many_arguments)]
fn in_gt<F: Float>(px: F, py: F, gx1: F, gy1: F, gx2: F, gy2: F, valid: bool) -> bool {
    let half = F::new(0.5);
    let cx = (gx1 + gx2) * half;
    let cy = (gy1 + gy2) * half;
    let mut w = gx2 - gx1;
    let mut h = gy2 - gy1;
    if valid && w < F::new(MIN_GT) {
        w = F::new(MIN_GT);
    }
    if valid && h < F::new(MIN_GT) {
        h = F::new(MIN_GT);
    }
    let d1 = px - (cx - w * half);
    let d2 = py - (cy - h * half);
    let d3 = (cx + w * half) - px;
    let d4 = (cy + h * half) - py;
    F::min(F::min(d1, d2), F::min(d3, d4)) > F::new(1e-9)
}

/// 1. Per anchor: decoded predicted box in pixels, `pd` `[B, A, 4]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn decode_kernel<A: Float, F: Float>(
    boxes: LinearView<'_, A>,
    anchors: LinearView<'_, F>,
    mut pd: LinearViewMut<'_, F>,
    na: u32,
    r: u32,
    total: u32,
    #[define(A, F)] _dtypes: [ElemType; 2],
) {
    let i = ABSOLUTE_POS;
    if i >= total as usize {
        terminate!();
    }
    let a = i % (na as usize);
    let b = i / (na as usize);
    let sa = na as usize;
    let base = b * 4 * (r as usize) * sa + a;
    let side = (r as usize) * sa;
    let (_m0, _s0, d0) = side_stats::<A, F>(&boxes, base, sa, r);
    let (_m1, _s1, d1) = side_stats::<A, F>(&boxes, base + side, sa, r);
    let (_m2, _s2, d2) = side_stats::<A, F>(&boxes, base + 2 * side, sa, r);
    let (_m3, _s3, d3) = side_stats::<A, F>(&boxes, base + 3 * side, sa, r);
    let ax = anchors.read(a * 3);
    let ay = anchors.read(a * 3 + 1);
    let st = anchors.read(a * 3 + 2);
    pd.write(i * 4, (ax - d0) * st);
    pd.write(i * 4 + 1, (ay - d1) * st);
    pd.write(i * 4 + 2, (ax + d2) * st);
    pd.write(i * 4 + 3, (ay + d3) * st);
}

/// 2. Per (image, gt, anchor): CIoU overlap and alignment metric `score^alpha * overlap^beta`, both zero outside
/// the (valid) gt box. `align`, `overlaps` `[B, M, A]`.
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn align_kernel<A: Float, F: Float>(
    scores: LinearView<'_, A>,
    pd: LinearView<'_, F>,
    anchors: LinearView<'_, F>,
    labels: LinearView<'_, F>,
    bboxes: LinearView<'_, F>,
    mask: LinearView<'_, F>,
    mut align: LinearViewMut<'_, F>,
    mut overlaps: LinearViewMut<'_, F>,
    na: u32,
    nm: u32,
    nc: u32,
    alpha: f32,
    beta: f32,
    total: u32,
    #[define(A, F)] _dtypes: [ElemType; 2],
) {
    let i = ABSOLUTE_POS;
    if i >= total as usize {
        terminate!();
    }
    let a = i % (na as usize);
    let bm = i / (na as usize);
    let b = bm / (nm as usize);
    let valid = mask.read(bm) > F::new(0.5);
    let gx1 = bboxes.read(bm * 4);
    let gy1 = bboxes.read(bm * 4 + 1);
    let gx2 = bboxes.read(bm * 4 + 2);
    let gy2 = bboxes.read(bm * 4 + 3);
    let st = anchors.read(a * 3 + 2);
    let px = anchors.read(a * 3) * st;
    let py = anchors.read(a * 3 + 1) * st;
    let mut ov = F::new(0.0);
    let mut al = F::new(0.0);
    if valid && in_gt::<F>(px, py, gx1, gy1, gx2, gy2, valid) {
        let p = b * (na as usize) + a;
        let c = ciou::<F>(gx1, gy1, gx2, gy2, pd.read(p * 4), pd.read(p * 4 + 1), pd.read(p * 4 + 2), pd.read(p * 4 + 3));
        ov = F::max(c, F::new(0.0));
        let lbl = u32::cast_from(F::max(labels.read(bm), F::new(0.0)));
        let x = F::cast_from(scores.read((b * (nc as usize) + (lbl as usize)) * (na as usize) + a));
        let s = F::new(1.0) / (F::new(1.0) + F::exp(-x));
        if ov > F::new(0.0) {
            al = F::powf(s, F::cast_from(alpha)) * F::powf(ov, F::cast_from(beta));
        }
    }
    align.write(i, al);
    overlaps.write(i, ov);
}

/// 3. One workgroup per (image, gt): indices of the `k` largest alignment values (ties: lowest index first, as
/// repeated argmax), `topk` `[B, M, k]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn topk_kernel<F: Float>(
    align: LinearView<'_, F>,
    mut topk: LinearViewMut<'_, u32>,
    na: u32,
    k: u32,
    #[define(F)] _dtype: ElemType,
) {
    let bm = CUBE_POS;
    let base = bm * (na as usize);
    let mut sv = Shared::<[F]>::new_slice(RED as usize);
    let mut si = Shared::<[u32]>::new_slice(RED as usize);
    // previous pick; every value is in [0, 1]
    let mut pv = F::new(2.0);
    let mut pi = 0u32;
    for r in 0..k {
        let mut bv = F::new(-1.0);
        let mut bi = 0xFFFF_FFFFu32;
        let mut i = UNIT_POS;
        while i < na {
            let v = align.read(base + i as usize);
            let after = v < pv || (v == pv && i > pi);
            if after && (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
            i += RED;
        }
        sv[UNIT_POS as usize] = bv;
        si[UNIT_POS as usize] = bi;
        sync_cube();
        let mut active = CUBE_DIM / 2;
        while active > 0 {
            if UNIT_POS < active {
                let ov = sv[(UNIT_POS + active) as usize];
                let oi = si[(UNIT_POS + active) as usize];
                let mv = sv[UNIT_POS as usize];
                let mi = si[UNIT_POS as usize];
                if ov > mv || (ov == mv && oi < mi) {
                    sv[UNIT_POS as usize] = ov;
                    si[UNIT_POS as usize] = oi;
                }
            }
            sync_cube();
            active /= 2;
        }
        pv = sv[0];
        pi = si[0];
        if UNIT_POS == 0 {
            topk.write(bm * (k as usize) + r as usize, pi);
        }
        sync_cube();
    }
}

/// 4. Per anchor: the assigned gt (`gt_of` `[B, A]` = gt index + 1, 0 for background). An anchor among the top k
/// of several gts goes to the one it overlaps most.
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn resolve_kernel<F: Float>(
    anchors: LinearView<'_, F>,
    bboxes: LinearView<'_, F>,
    mask: LinearView<'_, F>,
    overlaps: LinearView<'_, F>,
    topk: LinearView<'_, u32>,
    mut gt_of: LinearViewMut<'_, u32>,
    na: u32,
    nm: u32,
    k: u32,
    total: u32,
    #[define(F)] _dtype: ElemType,
) {
    let i = ABSOLUTE_POS;
    if i >= total as usize {
        terminate!();
    }
    let a = i % (na as usize);
    let b = i / (na as usize);
    let st = anchors.read(a * 3 + 2);
    let px = anchors.read(a * 3) * st;
    let py = anchors.read(a * 3 + 1) * st;
    let mut count = 0u32;
    let mut first = 0u32;
    let mut best_ov = F::new(-1.0);
    let mut best_m = 0u32;
    for m in 0..nm {
        let bm = b * (nm as usize) + m as usize;
        let valid = mask.read(bm) > F::new(0.5);
        let mut hit = false;
        for j in 0..k {
            if topk.read(bm * (k as usize) + j as usize) == a as u32 {
                hit = true;
            }
        }
        if hit && valid {
            let inside = in_gt::<F>(px, py, bboxes.read(bm * 4), bboxes.read(bm * 4 + 1), bboxes.read(bm * 4 + 2), bboxes.read(bm * 4 + 3), valid);
            if inside {
                if count == 0 {
                    first = m;
                }
                count += 1;
            }
        }
        let ov = overlaps.read(bm * (na as usize) + a);
        if ov > best_ov {
            best_ov = ov;
            best_m = m;
        }
    }
    let mut g = 0u32;
    if count > 1 {
        g = best_m + 1;
    } else if count == 1 {
        g = first + 1;
    }
    gt_of.write(i, g);
}

/// 5. One workgroup per (image, gt): the largest alignment and overlap over its assigned anchors, `pos` `[B, M, 2]`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn pos_max_kernel<F: Float>(
    align: LinearView<'_, F>,
    overlaps: LinearView<'_, F>,
    gt_of: LinearView<'_, u32>,
    mut pos: LinearViewMut<'_, F>,
    na: u32,
    nm: u32,
    #[define(F)] _dtype: ElemType,
) {
    let bm = CUBE_POS;
    let b = bm / (nm as usize);
    let m = (bm % (nm as usize)) as u32;
    let mut sa = Shared::<[F]>::new_slice(RED as usize);
    let mut so = Shared::<[F]>::new_slice(RED as usize);
    let mut ma = F::new(0.0);
    let mut mo = F::new(0.0);
    let mut i = UNIT_POS;
    while i < na {
        if gt_of.read(b * (na as usize) + i as usize) == m + 1 {
            ma = F::max(ma, align.read(bm * (na as usize) + i as usize));
            mo = F::max(mo, overlaps.read(bm * (na as usize) + i as usize));
        }
        i += RED;
    }
    sa[UNIT_POS as usize] = ma;
    so[UNIT_POS as usize] = mo;
    sync_cube();
    let mut active = CUBE_DIM / 2;
    while active > 0 {
        if UNIT_POS < active {
            let x = sa[(UNIT_POS + active) as usize];
            let y = so[(UNIT_POS + active) as usize];
            sa[UNIT_POS as usize] = F::max(sa[UNIT_POS as usize], x);
            so[UNIT_POS as usize] = F::max(so[UNIT_POS as usize], y);
        }
        sync_cube();
        active /= 2;
    }
    if UNIT_POS == 0 {
        pos.write(bm * 2, sa[0]);
        pos.write(bm * 2 + 1, so[0]);
    }
}

/// `-(wl * log p[tl] + wr * log p[tr])` for one side, `t` the target distance in bins.
#[cube]
fn dfl_side<A: Float, F: Float>(boxes: &LinearView<'_, A>, base: usize, stride: usize, mx: F, s: F, t: F) -> F {
    let tl = u32::cast_from(F::floor(t));
    let wl = F::cast_from(tl + 1) - t;
    let wr = F::new(1.0) - wl;
    let lse = mx + F::ln(s);
    let ll = F::cast_from(boxes.read(base + (tl as usize) * stride)) - lse;
    let lr = F::cast_from(boxes.read(base + ((tl + 1) as usize) * stride)) - lse;
    -(ll * wl + lr * wr)
}

/// 6. Per anchor: target score and box, and the unnormalised losses. `partial` `[B*A, 4]` = (box, cls, dfl,
/// target score); `assigned` `[B, A, 6]`.
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn loss_kernel<A: Float, F: Float>(
    boxes: LinearView<'_, A>,
    scores: LinearView<'_, A>,
    anchors: LinearView<'_, F>,
    labels: LinearView<'_, F>,
    bboxes: LinearView<'_, F>,
    align: LinearView<'_, F>,
    gt_of: LinearView<'_, u32>,
    pos: LinearView<'_, F>,
    mut partial: LinearViewMut<'_, F>,
    mut assigned: LinearViewMut<'_, F>,
    na: u32,
    nm: u32,
    nc: u32,
    r: u32,
    total: u32,
    #[define(A, F)] _dtypes: [ElemType; 2],
) {
    let i = ABSOLUTE_POS;
    if i >= total as usize {
        terminate!();
    }
    let sa = na as usize;
    let a = i % sa;
    let b = i / sa;
    let ax = anchors.read(a * 3);
    let ay = anchors.read(a * 3 + 1);
    let st = anchors.read(a * 3 + 2);
    let g = gt_of.read(i);
    let mut norm = F::new(0.0);
    let mut label = 0u32;
    let mut t1 = F::new(0.0);
    let mut t2 = F::new(0.0);
    let mut t3 = F::new(0.0);
    let mut t4 = F::new(0.0);
    if g > 0 {
        let bm = b * (nm as usize) + (g - 1) as usize;
        norm = align.read(bm * sa + a) * pos.read(bm * 2 + 1) / (pos.read(bm * 2) + F::new(1e-9));
        label = u32::cast_from(F::max(labels.read(bm), F::new(0.0)));
        t1 = bboxes.read(bm * 4) / st;
        t2 = bboxes.read(bm * 4 + 1) / st;
        t3 = bboxes.read(bm * 4 + 2) / st;
        t4 = bboxes.read(bm * 4 + 3) / st;
    }

    let mut cls = F::new(0.0);
    for c in 0..nc {
        let x = F::cast_from(scores.read((b * (nc as usize) + c as usize) * sa + a));
        let mut t = F::new(0.0);
        if c == label {
            t = norm;
        }
        cls += F::max(x, F::new(0.0)) - x * t + F::ln(F::exp(-F::abs(x)) + F::new(1.0));
    }

    let mut box_l = F::new(0.0);
    let mut dfl = F::new(0.0);
    if norm > F::new(0.0) {
        let base = b * 4 * (r as usize) * sa + a;
        let side = (r as usize) * sa;
        let (m0, s0, d0) = side_stats::<A, F>(&boxes, base, sa, r);
        let (m1, s1, d1) = side_stats::<A, F>(&boxes, base + side, sa, r);
        let (m2, s2, d2) = side_stats::<A, F>(&boxes, base + 2 * side, sa, r);
        let (m3, s3, d3) = side_stats::<A, F>(&boxes, base + 3 * side, sa, r);
        let iou = ciou::<F>(ax - d0, ay - d1, ax + d2, ay + d3, t1, t2, t3, t4);
        box_l = (F::new(1.0) - iou) * norm;
        let hi = F::cast_from(r) - F::new(1.01);
        let lo = F::new(0.0);
        let l0 = dfl_side::<A, F>(&boxes, base, sa, m0, s0, F::clamp(ax - t1, lo, hi));
        let l1 = dfl_side::<A, F>(&boxes, base + side, sa, m1, s1, F::clamp(ay - t2, lo, hi));
        let l2 = dfl_side::<A, F>(&boxes, base + 2 * side, sa, m2, s2, F::clamp(t3 - ax, lo, hi));
        let l3 = dfl_side::<A, F>(&boxes, base + 3 * side, sa, m3, s3, F::clamp(t4 - ay, lo, hi));
        dfl = (l0 + l1 + l2 + l3) * F::new(0.25) * norm;
    }
    partial.write(i * 4, box_l);
    partial.write(i * 4 + 1, cls);
    partial.write(i * 4 + 2, dfl);
    partial.write(i * 4 + 3, norm);
    assigned.write(i * 6, norm);
    assigned.write(i * 6 + 1, F::cast_from(label));
    assigned.write(i * 6 + 2, t1);
    assigned.write(i * 6 + 3, t2);
    assigned.write(i * 6 + 4, t3);
    assigned.write(i * 6 + 5, t4);
}

/// 7. One workgroup: sums of the partials; `items` `[3]` = gain-weighted (box, cls, dfl) / max(sum of target
/// scores, 1), and `denom` `[1]` = that divisor.
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn final_kernel<F: Float>(
    partial: LinearView<'_, F>,
    mut items: LinearViewMut<'_, F>,
    mut denom: LinearViewMut<'_, F>,
    n: u32,
    box_gain: f32,
    cls_gain: f32,
    dfl_gain: f32,
    #[define(F)] _dtype: ElemType,
) {
    let mut sm = Shared::<[F]>::new_slice(4 * RED as usize);
    let mut acc0 = F::new(0.0);
    let mut acc1 = F::new(0.0);
    let mut acc2 = F::new(0.0);
    let mut acc3 = F::new(0.0);
    let mut i = UNIT_POS;
    while i < n {
        let o = (i as usize) * 4;
        acc0 += partial.read(o);
        acc1 += partial.read(o + 1);
        acc2 += partial.read(o + 2);
        acc3 += partial.read(o + 3);
        i += RED;
    }
    let u = UNIT_POS as usize;
    sm[u] = acc0;
    sm[RED as usize + u] = acc1;
    sm[2 * RED as usize + u] = acc2;
    sm[3 * RED as usize + u] = acc3;
    sync_cube();
    let mut active = CUBE_DIM / 2;
    while active > 0 {
        if UNIT_POS < active {
            for c in 0..4u32 {
                let o = (c * RED) as usize;
                let other = sm[o + u + active as usize];
                sm[o + u] += other;
            }
        }
        sync_cube();
        active /= 2;
    }
    if UNIT_POS == 0 {
        let tss = F::max(sm[3 * RED as usize], F::new(1.0));
        items.write(0, sm[0] / tss * F::cast_from(box_gain));
        items.write(1, sm[RED as usize] / tss * F::cast_from(cls_gain));
        items.write(2, sm[2 * RED as usize] / tss * F::cast_from(dfl_gain));
        denom.write(0, tss);
    }
}

/// Gradient of one side's DFL logits: `dd` (upstream gradient of the expectation, from the box loss) times
/// `s_j (j - d)`, plus the DFL loss gradient `wd * (s_j - wl [j = tl] - wr [j = tr])`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn side_grad<A: Float, F: Float>(
    boxes: &LinearView<'_, A>,
    out: &mut LinearViewMut<'_, A>,
    base: usize,
    stride: usize,
    r: u32,
    dd: F,
    wd: F,
    t: F,
) {
    let (mx, s, d) = side_stats::<A, F>(boxes, base, stride, r);
    let tl = u32::cast_from(F::floor(t));
    let wl = F::cast_from(tl + 1) - t;
    let wr = F::new(1.0) - wl;
    for j in 0..r {
        let idx = base + (j as usize) * stride;
        let p = F::exp(F::cast_from(boxes.read(idx)) - mx) / s;
        let mut onehot = F::new(0.0);
        if j == tl {
            onehot = wl;
        }
        if j == tl + 1 {
            onehot = wr;
        }
        let g = dd * p * (F::cast_from(j) - d) + wd * (p - onehot);
        out.write(idx, A::cast_from(g));
    }
}

/// Backward: per anchor, the gradients of the three loss items with respect to `boxes` and `scores`, scaled by the
/// upstream gradient `grad` `[3]`.
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::too_many_arguments)]
fn backward_kernel<A: Float, F: Float>(
    boxes: LinearView<'_, A>,
    scores: LinearView<'_, A>,
    anchors: LinearView<'_, F>,
    assigned: LinearView<'_, F>,
    denom: LinearView<'_, F>,
    grad: LinearView<'_, F>,
    mut gboxes: LinearViewMut<'_, A>,
    mut gscores: LinearViewMut<'_, A>,
    na: u32,
    nc: u32,
    r: u32,
    box_gain: f32,
    cls_gain: f32,
    dfl_gain: f32,
    total: u32,
    #[define(A, F)] _dtypes: [ElemType; 2],
) {
    let i = ABSOLUTE_POS;
    if i >= total as usize {
        terminate!();
    }
    let sa = na as usize;
    let a = i % sa;
    let b = i / sa;
    let tss = denom.read(0);
    let bs = grad.read(0) * F::cast_from(box_gain) / tss;
    let cs = grad.read(1) * F::cast_from(cls_gain) / tss;
    let ds = grad.read(2) * F::cast_from(dfl_gain) / tss;
    let norm = assigned.read(i * 6);
    let label = u32::cast_from(assigned.read(i * 6 + 1));

    for c in 0..nc {
        let idx = (b * (nc as usize) + c as usize) * sa + a;
        let x = F::cast_from(scores.read(idx));
        let mut t = F::new(0.0);
        if c == label {
            t = norm;
        }
        let sig = F::new(1.0) / (F::new(1.0) + F::exp(-x));
        gscores.write(idx, A::cast_from((sig - t) * cs));
    }

    let base = b * 4 * (r as usize) * sa + a;
    let side = (r as usize) * sa;
    if norm > F::new(0.0) {
        let ax = anchors.read(a * 3);
        let ay = anchors.read(a * 3 + 1);
        let t1 = assigned.read(i * 6 + 2);
        let t2 = assigned.read(i * 6 + 3);
        let t3 = assigned.read(i * 6 + 4);
        let t4 = assigned.read(i * 6 + 5);
        let (_m0, _s0, d0) = side_stats::<A, F>(&boxes, base, sa, r);
        let (_m1, _s1, d1) = side_stats::<A, F>(&boxes, base + side, sa, r);
        let (_m2, _s2, d2) = side_stats::<A, F>(&boxes, base + 2 * side, sa, r);
        let (_m3, _s3, d3) = side_stats::<A, F>(&boxes, base + 3 * side, sa, r);
        let (g1, g2, g3, g4) = ciou_grad::<F>(ax - d0, ay - d1, ax + d2, ay + d3, t1, t2, t3, t4);
        // box loss = (1 - ciou) * norm; x1 = ax - d0, y1 = ay - d1, x2 = ax + d2, y2 = ay + d3
        let w = -norm * bs;
        let wd = ds * norm * F::new(0.25);
        let hi = F::cast_from(r) - F::new(1.01);
        let lo = F::new(0.0);
        side_grad::<A, F>(&boxes, &mut gboxes, base, sa, r, -w * g1, wd, F::clamp(ax - t1, lo, hi));
        side_grad::<A, F>(&boxes, &mut gboxes, base + side, sa, r, -w * g2, wd, F::clamp(ay - t2, lo, hi));
        side_grad::<A, F>(&boxes, &mut gboxes, base + 2 * side, sa, r, w * g3, wd, F::clamp(t3 - ax, lo, hi));
        side_grad::<A, F>(&boxes, &mut gboxes, base + 3 * side, sa, r, w * g4, wd, F::clamp(t4 - ay, lo, hi));
    } else {
        for j in 0..4 * r {
            gboxes.write(base + (j as usize) * sa, A::cast_from(F::new(0.0)));
        }
    }
}

fn addr(ts: &[&CubeTensor]) -> AddressType {
    ts.iter().map(|t| t.required_address_type()).max().unwrap_or_default()
}


/// Fused forward. Returns `(items [3], assigned [B, A, 6], denom [1])` (see the module docs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn detection_loss_fwd(
    boxes: CubeTensor,
    scores: CubeTensor,
    anchors: CubeTensor,
    labels: CubeTensor,
    bboxes: CubeTensor,
    mask: CubeTensor,
    topk: u32,
    alpha: f32,
    beta: f32,
    gains: [f32; 3],
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let [boxes, scores, anchors, labels, bboxes, mask] = [boxes, scores, anchors, labels, bboxes, mask].map(into_contiguous);
    let (bs, b4r, na) = (boxes.shape()[0], boxes.shape()[1], boxes.shape()[2]);
    let nc = scores.shape()[1];
    let nm = labels.shape().num_elements() / bs;
    let r = b4r / 4;
    let k = (topk as usize).min(na);
    let client = boxes.client.clone();
    let dev = boxes.device.clone();
    let f = anchors.dtype;
    assert_eq!(f, DType::F32, "fused loss: anchors and targets must be f32");
    let alloc = |s: &[usize], d: DType| empty_device_dtype(client.clone(), dev.clone(), Shape::from(s.to_vec()), d);
    let pd = alloc(&[bs, na, 4], f);
    let align = alloc(&[bs, nm, na], f);
    let overlaps = alloc(&[bs, nm, na], f);
    let topk_idx = alloc(&[bs, nm, k], DType::U32);
    let gt_of = alloc(&[bs, na], DType::U32);
    let pos = alloc(&[bs, nm, 2], f);
    let partial = alloc(&[bs * na, 4], f);
    let assigned = alloc(&[bs, na, 6], f);
    let items = alloc(&[3], f);
    let denom = alloc(&[1], f);
    let dts = [dtype_to_storage_type(boxes.dtype), dtype_to_storage_type(f)];
    let ft = dtype_to_storage_type(f);
    let n_ba = bs * na;
    let n_bma = bs * nm * na;
    let cd_ba = CubeDim::new(&client, n_ba);
    let cc_ba = calculate_cube_count_elemwise(&client, n_ba, cd_ba);
    let cd_bma = CubeDim::new(&client, n_bma);
    let cc_bma = calculate_cube_count_elemwise(&client, n_bma, cd_bma);
    let groups = CubeCount::Static((bs * nm) as u32, 1, 1);
    let red = CubeDim::new_1d(RED);
    unsafe {
        decode_kernel::launch_unchecked(
            &client, cc_ba.clone(), cd_ba, addr(&[&boxes, &pd]),
            boxes.clone().into_linear_view(), anchors.clone().into_linear_view(), pd.clone().into_linear_view(),
            na as u32, r as u32, n_ba as u32, dts,
        );
        align_kernel::launch_unchecked(
            &client, cc_bma, cd_bma, addr(&[&scores, &align]),
            scores.clone().into_linear_view(), pd.into_linear_view(), anchors.clone().into_linear_view(),
            labels.clone().into_linear_view(), bboxes.clone().into_linear_view(), mask.clone().into_linear_view(),
            align.clone().into_linear_view(), overlaps.clone().into_linear_view(),
            na as u32, nm as u32, nc as u32, alpha, beta, n_bma as u32, dts,
        );
        topk_kernel::launch_unchecked(
            &client, groups.clone(), red, addr(&[&align]),
            align.clone().into_linear_view(), topk_idx.clone().into_linear_view(), na as u32, k as u32, ft,
        );
        resolve_kernel::launch_unchecked(
            &client, cc_ba.clone(), cd_ba, addr(&[&overlaps]),
            anchors.clone().into_linear_view(), bboxes.clone().into_linear_view(), mask.into_linear_view(),
            overlaps.clone().into_linear_view(), topk_idx.into_linear_view(), gt_of.clone().into_linear_view(),
            na as u32, nm as u32, k as u32, n_ba as u32, ft,
        );
        pos_max_kernel::launch_unchecked(
            &client, groups, red, addr(&[&align]),
            align.clone().into_linear_view(), overlaps.into_linear_view(), gt_of.clone().into_linear_view(),
            pos.clone().into_linear_view(), na as u32, nm as u32, ft,
        );
        loss_kernel::launch_unchecked(
            &client, cc_ba, cd_ba, addr(&[&boxes, &scores, &align, &partial]),
            boxes.into_linear_view(), scores.into_linear_view(), anchors.into_linear_view(), labels.into_linear_view(),
            bboxes.into_linear_view(), align.into_linear_view(), gt_of.into_linear_view(), pos.into_linear_view(),
            partial.clone().into_linear_view(), assigned.clone().into_linear_view(),
            na as u32, nm as u32, nc as u32, r as u32, n_ba as u32, dts,
        );
        final_kernel::launch_unchecked(
            &client, CubeCount::Static(1, 1, 1), red, addr(&[&partial]),
            partial.into_linear_view(), items.clone().into_linear_view(), denom.clone().into_linear_view(),
            n_ba as u32, gains[0], gains[1], gains[2], ft,
        );
    }
    (items, assigned, denom)
}

/// Fused backward: `(d boxes, d scores)` for the upstream gradient `grad` `[3]` of the loss items.
#[allow(clippy::too_many_arguments)]
pub(crate) fn detection_loss_bwd(
    boxes: CubeTensor,
    scores: CubeTensor,
    anchors: CubeTensor,
    assigned: CubeTensor,
    denom: CubeTensor,
    grad: CubeTensor,
    gains: [f32; 3],
) -> (CubeTensor, CubeTensor) {
    let [boxes, scores, anchors, assigned, denom, grad] = [boxes, scores, anchors, assigned, denom, grad].map(into_contiguous);
    let (bs, b4r, na) = (boxes.shape()[0], boxes.shape()[1], boxes.shape()[2]);
    let nc = scores.shape()[1];
    let client = boxes.client.clone();
    let gboxes = empty_device_dtype(client.clone(), boxes.device.clone(), boxes.shape(), boxes.dtype);
    let gscores = empty_device_dtype(client.clone(), scores.device.clone(), scores.shape(), scores.dtype);
    let grad = if grad.dtype == anchors.dtype { grad } else { burn_cubecl::kernel::cast(grad, anchors.dtype) };
    let dts = [dtype_to_storage_type(boxes.dtype), dtype_to_storage_type(anchors.dtype)];
    let n = bs * na;
    let cd = CubeDim::new(&client, n);
    let cc = calculate_cube_count_elemwise(&client, n, cd);
    unsafe {
        backward_kernel::launch_unchecked(
            &client, cc, cd, addr(&[&boxes, &scores, &gboxes, &gscores]),
            boxes.into_linear_view(), scores.into_linear_view(), anchors.into_linear_view(), assigned.into_linear_view(),
            denom.into_linear_view(), grad.into_linear_view(), gboxes.clone().into_linear_view(),
            gscores.clone().into_linear_view(),
            na as u32, nc as u32, (b4r / 4) as u32, gains[0], gains[1], gains[2], n as u32, dts,
        );
    }
    (gboxes, gscores)
}
