// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::model::RawOutput;
use burn::prelude::*;
use burn::tensor::activation::sigmoid;

/// Softmax written with exp/sum so every step is an op the ONNX exporter can lower.
/// There is no max-subtraction or clamp (neither is exportable), so this is only safe for logits well below
/// ~80 in magnitude, which holds for DFL bins and the BN-normalised attention scores it is used on.
pub fn softmax<const D: usize>(x: Tensor<D>, dim: usize) -> Tensor<D> {
    let e = x.exp();
    e.clone() / e.sum_dim(dim)
}

/// Anchor centres (x+0.5, y+0.5 in grid units) and strides, `[A, 2]` and `[A, 1]`.
pub fn make_anchors(feat_hw: &[[usize; 2]], strides: &[usize], device: &Device) -> (Tensor<2>, Tensor<2>) {
    let mut pts = Vec::new();
    let mut st = Vec::new();
    for (hw, &s) in feat_hw.iter().zip(strides) {
        for y in 0..hw[0] {
            for x in 0..hw[1] {
                pts.push(x as f32 + 0.5);
                pts.push(y as f32 + 0.5);
                st.push(s as f32);
            }
        }
    }
    let a = st.len();
    (
        Tensor::<2>::from_data(TensorData::new(pts, [a, 2]), device),
        Tensor::<2>::from_data(TensorData::new(st, [a, 1]), device),
    )
}

/// Same anchors laid out channel-first: `[1, 2, A]` and `[1, 1, A]` (no transpose op in the graph).
pub fn make_anchors_cf(feat_hw: &[[usize; 2]], strides: &[usize], device: &Device) -> (Tensor<3>, Tensor<3>) {
    let a: usize = feat_hw.iter().map(|h| h[0] * h[1]).sum();
    let (mut xs, mut ys, mut st) = (Vec::with_capacity(a), Vec::with_capacity(a), Vec::with_capacity(a));
    for (hw, &s) in feat_hw.iter().zip(strides) {
        for y in 0..hw[0] {
            for x in 0..hw[1] {
                xs.push(x as f32 + 0.5);
                ys.push(y as f32 + 0.5);
                st.push(s as f32);
            }
        }
    }
    xs.extend(ys);
    (Tensor::<3>::from_data(TensorData::new(xs, [1, 2, a]), device), Tensor::<3>::from_data(TensorData::new(st, [1, 1, a]), device))
}

/// DFL expectation: `[B, 4*reg_max, A]` -> `[B, 4, A]`.
pub fn dfl(boxes: Tensor<3>, reg_max: usize) -> Tensor<3> {
    let [b, _, a] = boxes.dims();
    let device = boxes.device();
    let p = softmax(boxes.reshape([b, 4, reg_max, a]), 2);
    let proj = Tensor::<1>::from_data(TensorData::new((0..reg_max).map(|i| i as f32).collect::<Vec<_>>(), [reg_max]), &device)
        .reshape([1, 1, reg_max, 1]);
    (p * proj).sum_dim(2).reshape([b, 4, a])
}

/// Decode into `[B, 4 + nc, A]` with xywh boxes in input pixels and sigmoid scores.
pub fn decode(raw: &RawOutput, strides: &[usize], reg_max: usize) -> Tensor<3> {
    let device = raw.boxes.device();
    let (anchors, st) = make_anchors_cf(&raw.feat_hw, strides, &device);
    let d = dfl(raw.boxes.clone(), reg_max);
    let lt = d.clone().narrow(1, 0, 2);
    let rb = d.narrow(1, 2, 2);
    let x1y1 = anchors.clone() - lt;
    let x2y2 = anchors + rb;
    let c = (x1y1.clone() + x2y2.clone()).mul_scalar(0.5);
    let wh = x2y2 - x1y1;
    let boxes = Tensor::cat(vec![c, wh], 1) * st;
    Tensor::cat(vec![boxes, sigmoid(raw.scores.clone())], 1)
}
