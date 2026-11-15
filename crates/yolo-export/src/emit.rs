// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::graph::Graph;
use crate::proto::{Dim, FLOAT, Model, ValueInfo};
use crate::{MAX_OPSET, MIN_OPSET};
use anyhow::{Result, bail};
use burn::prelude::*;
use yolo_core::blocks::{Attention, Bottleneck, C2f, C2psa, C3k, ConvBlock, Inner, PsaBlock, Sppf};
use yolo_core::model::{Branch, Layer};
use yolo_core::Yolo;

#[derive(Clone, Copy, Debug)]
pub struct ExportOptions {
    pub imgsz: usize,
    pub opset: i64,
    /// Leave the batch axis symbolic; otherwise it is fixed to `batch`.
    pub dynamic_batch: bool,
    pub batch: usize,
}

impl ExportOptions {
    pub fn new(imgsz: usize, opset: i64) -> Self {
        Self { imgsz, opset, dynamic_batch: false, batch: 1 }
    }
}

/// Lowest ONNX IR version that supports the opset (a higher IR would also be accepted).
fn ir_version(opset: i64) -> i64 {
    match opset {
        ..=11 => 6,
        12..=14 => 7,
        15..=18 => 8,
        19..=20 => 9,
        21..=22 => 10,
        23 => 11,
        _ => 12,
    }
}

fn v1(t: &Tensor<1>) -> Vec<f32> {
    t.clone().into_data().try_to_vec::<f32>().expect("f32 parameter")
}

#[derive(Clone, Copy)]
struct Shape {
    c: usize,
    h: usize,
    w: usize,
}

struct Emitter {
    g: Graph,
}

impl Emitter {
    /// Conv (+ folded BN) (+ SiLU).
    fn conv_block(&mut self, cb: &ConvBlock, x: &str, s: Shape) -> (String, Shape) {
        let w = cb.conv.weight.val();
        let [co, ci_g, kh, kw] = w.dims();
        let mut wd = w.into_data().try_to_vec::<f32>().expect("f32 weight");
        let gamma = v1(&cb.bn.gamma.val());
        let beta = v1(&cb.bn.beta.val());
        let mean = v1(&cb.bn.running_mean.value());
        let var = v1(&cb.bn.running_var.value());
        let per = ci_g * kh * kw;
        let mut bias = vec![0f32; co];
        for o in 0..co {
            let scale = gamma[o] / (var[o] + cb.bn.epsilon as f32).sqrt();
            for v in &mut wd[o * per..(o + 1) * per] {
                *v *= scale;
            }
            bias[o] = beta[o] - mean[o] * scale;
        }
        let wn = self.g.f32_init("w", &[co, ci_g, kh, kw], &wd);
        let bn = self.g.f32_init("b", &[co], &bias);
        let (stride, pad) = (cb.conv.stride, [kh / 2, kw / 2]);
        let y = self.g.conv(x, wn, bn, [kh, kw], stride, pad, cb.conv.groups);
        let y = if cb.act { self.g.silu(&y) } else { y };
        let ho = (s.h + 2 * pad[0] - kh) / stride[0] + 1;
        let wo = (s.w + 2 * pad[1] - kw) / stride[1] + 1;
        (y, Shape { c: co, h: ho, w: wo })
    }

    fn bottleneck(&mut self, b: &Bottleneck, x: &str, s: Shape) -> (String, Shape) {
        let (y, s1) = self.conv_block(&b.cv1, x, s);
        let (y, s2) = self.conv_block(&b.cv2, &y, s1);
        if b.add { (self.g.add(x, &y), s2) } else { (y, s2) }
    }

    fn c3k(&mut self, m: &C3k, x: &str, s: Shape) -> (String, Shape) {
        let (mut a, mut sa) = self.conv_block(&m.cv1, x, s);
        for b in &m.m {
            (a, sa) = self.bottleneck(b, &a, sa);
        }
        let (b2, _) = self.conv_block(&m.cv2, x, s);
        let cat = self.g.concat(vec![a, b2], 1);
        self.conv_block(&m.cv3, &cat, Shape { c: sa.c * 2, ..sa })
    }

    fn c2f(&mut self, m: &C2f, x: &str, s: Shape) -> (String, Shape) {
        let (y, sy) = self.conv_block(&m.cv1, x, s);
        let mut parts = self.g.split(&y, &[m.c, m.c], 1);
        let sc = Shape { c: m.c, ..sy };
        for inner in &m.m {
            let last = parts.last().unwrap().clone();
            let o = match inner {
                Inner::Bottleneck(b) => self.bottleneck(b, &last, sc).0,
                Inner::C3k(c) => self.c3k(c, &last, sc).0,
            };
            parts.push(o);
        }
        let n = parts.len();
        let cat = self.g.concat(parts, 1);
        self.conv_block(&m.cv2, &cat, Shape { c: n * m.c, ..sy })
    }

    fn sppf(&mut self, m: &Sppf, x: &str, s: Shape) -> (String, Shape) {
        let (a, sa) = self.conv_block(&m.cv1, x, s);
        let p1 = self.g.maxpool(&a, 5);
        let p2 = self.g.maxpool(&p1, 5);
        let p3 = self.g.maxpool(&p2, 5);
        let cat = self.g.concat(vec![a, p1, p2, p3], 1);
        self.conv_block(&m.cv2, &cat, Shape { c: sa.c * 4, ..sa })
    }

    fn attention(&mut self, m: &Attention, x: &str, s: Shape) -> String {
        let (heads, kd, hd) = (m.num_heads as i64, m.key_dim as i64, m.head_dim as i64);
        let n = (s.h * s.w) as i64;
        let (qkv, _) = self.conv_block(&m.qkv, x, s);
        let r = self.g.reshape(&qkv, &[-1, heads, 2 * kd + hd, n]);
        let p = self.g.split(&r, &[kd as usize, kd as usize, hd as usize], 2);
        let scale = self.g.f32_init("scale", &[1], &[(m.key_dim as f32).powf(-0.5)]);
        let q = self.g.mul(&p[0], &scale);
        let qt = self.g.transpose(&q, &[0, 1, 3, 2]);
        let logits = self.g.matmul(&qt, &p[1]);
        let attn = self.g.softmax_last(&logits, 4);
        let at = self.g.transpose(&attn, &[0, 1, 3, 2]);
        let o = self.g.matmul(&p[2], &at);
        let o = self.g.reshape(&o, &[-1, s.c as i64, s.h as i64, s.w as i64]);
        let v = self.g.reshape(&p[2], &[-1, s.c as i64, s.h as i64, s.w as i64]);
        let (pe, _) = self.conv_block(&m.pe, &v, s);
        let sum = self.g.add(&o, &pe);
        self.conv_block(&m.proj, &sum, s).0
    }

    fn psa_block(&mut self, m: &PsaBlock, x: &str, s: Shape) -> String {
        let a = self.attention(&m.attn, x, s);
        let x1 = self.g.add(x, &a);
        let mut f = x1.clone();
        for l in &m.ffn {
            f = self.conv_block(l, &f, s).0;
        }
        self.g.add(&x1, &f)
    }

    fn c2psa(&mut self, m: &C2psa, x: &str, s: Shape) -> (String, Shape) {
        let (y, sy) = self.conv_block(&m.cv1, x, s);
        let p = self.g.split(&y, &[m.c, m.c], 1);
        let sc = Shape { c: m.c, ..sy };
        let mut b = p[1].clone();
        for blk in &m.m {
            b = self.psa_block(blk, &b, sc);
        }
        let cat = self.g.concat(vec![p[0].clone(), b], 1);
        self.conv_block(&m.cv2, &cat, Shape { c: 2 * m.c, ..sy })
    }

    /// Detect-head branch on one level, flattened to `[B, C, H*W]`.
    fn branch(&mut self, br: &Branch, x: &str, s: Shape) -> (String, usize) {
        let (mut y, mut sy) = (x.to_string(), s);
        for l in br.s0.iter().chain(br.s1.iter()) {
            (y, sy) = self.conv_block(l, &y, sy);
        }
        let w = br.out.weight.val();
        let [co, ci, _, _] = w.dims();
        let wn = self.g.f32_init("w", &[co, ci, 1, 1], &w.into_data().try_to_vec::<f32>().unwrap());
        let bias = v1(&br.out.bias.as_ref().expect("output conv has bias").val());
        let bn = self.g.f32_init("b", &[co], &bias);
        let o = self.g.conv(&y, wn, bn, [1, 1], [1, 1], [0, 0], 1);
        (self.g.reshape(&o, &[-1, co as i64, (sy.h * sy.w) as i64]), co)
    }
}

/// Anchor centres and strides laid out `[1, 2, A]` / `[1, 1, A]`, flattened row-major.
fn anchors(hw: &[(usize, usize)], strides: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let (mut xs, mut ys, mut st) = (Vec::new(), Vec::new(), Vec::new());
    for (&(h, w), &s) in hw.iter().zip(strides) {
        for y in 0..h {
            for x in 0..w {
                xs.push(x as f32 + 0.5);
                ys.push(y as f32 + 0.5);
                st.push(s as f32);
            }
        }
    }
    xs.extend(ys);
    (xs, st)
}

/// Build an ONNX model (serialised protobuf bytes) for `yolo`. Output `output0` is `[B, 4 + nc, A]`:
/// centre-xywh boxes in input pixels followed by sigmoid class scores.
pub fn export_onnx(yolo: &Yolo, opts: &ExportOptions) -> Result<Vec<u8>> {
    if !(MIN_OPSET..=MAX_OPSET).contains(&opts.opset) {
        bail!("opset {} is not supported (supported: {MIN_OPSET}..={MAX_OPSET})", opts.opset);
    }
    if !opts.imgsz.is_multiple_of(32) {
        bail!("imgsz must be a multiple of 32, got {}", opts.imgsz);
    }
    let cfg = yolo.cfg;
    let mut em = Emitter { g: Graph::new(opts.opset) };
    let input = "images".to_string();
    let s0 = Shape { c: 3, h: opts.imgsz, w: opts.imgsz };

    let mut outs: Vec<(String, Shape)> = Vec::new();
    let mut cur = (input.clone(), s0);
    for (i, layer) in yolo.net.layers.iter().enumerate() {
        let from = &yolo.froms()[i];
        let get = |f: isize, cur: &(String, Shape), outs: &Vec<(String, Shape)>| if f == -1 { cur.clone() } else { outs[f as usize].clone() };
        cur = match layer {
            Layer::Conv(l) => em.conv_block(l, &cur.0, cur.1),
            Layer::C2f(l) => em.c2f(l, &cur.0, cur.1),
            Layer::Sppf(l) => em.sppf(l, &cur.0, cur.1),
            Layer::C2psa(l) => em.c2psa(l, &cur.0, cur.1),
            Layer::Up(_) => {
                let y = em.g.upsample2x(&cur.0);
                (y, Shape { c: cur.1.c, h: cur.1.h * 2, w: cur.1.w * 2 })
            }
            Layer::Cat(_) => {
                let ts: Vec<(String, Shape)> = from.iter().map(|&f| get(f, &cur, &outs)).collect();
                let c = ts.iter().map(|t| t.1.c).sum();
                let sh = Shape { c, ..ts[0].1 };
                (em.g.concat(ts.into_iter().map(|t| t.0).collect(), 1), sh)
            }
        };
        outs.push(cur.clone());
    }

    // ---- Detect head
    let feats: Vec<(String, Shape)> = yolo.detect_from().iter().map(|&d| outs[d as usize].clone()).collect();
    let hw: Vec<(usize, usize)> = feats.iter().map(|f| (f.1.h, f.1.w)).collect();
    let (mut boxes, mut scores) = (Vec::new(), Vec::new());
    for (i, (name, sh)) in feats.iter().enumerate() {
        boxes.push(em.branch(&yolo.net.detect.cv2[i], name, *sh).0);
        scores.push(em.branch(&yolo.net.detect.cv3[i], name, *sh).0);
    }
    let a: usize = hw.iter().map(|&(h, w)| h * w).sum();
    let boxes = em.g.concat(boxes, 2); // [B, 4*reg_max, A]
    let scores = em.g.concat(scores, 2); // [B, nc, A]

    let rm = cfg.reg_max as i64;
    let d = em.g.reshape(&boxes, &[-1, 4, rm, a as i64]);
    let d = em.g.transpose(&d, &[0, 1, 3, 2]); // [B,4,A,reg_max]
    let d = em.g.softmax_last(&d, 4);
    let proj = em.g.f32_init("proj", &[cfg.reg_max, 1], &(0..cfg.reg_max).map(|i| i as f32).collect::<Vec<_>>());
    let d = em.g.matmul(&d, &proj); // [B,4,A,1]
    let d = em.g.reshape(&d, &[-1, 4, a as i64]);
    let lt_rb = em.g.split(&d, &[2, 2], 1);
    let (anc, st) = anchors(&hw, &yolo.strides);
    let anc = em.g.f32_init("anchors", &[1, 2, a], &anc);
    let st = em.g.f32_init("strides", &[1, 1, a], &st);
    let x1y1 = em.g.sub(&anc, &lt_rb[0]);
    let x2y2 = em.g.add(&anc, &lt_rb[1]);
    let half = em.g.f32_init("half", &[1], &[0.5]);
    let sum = em.g.add(&x1y1, &x2y2);
    let c = em.g.mul(&sum, &half);
    let wh = em.g.sub(&x2y2, &x1y1);
    let xywh = em.g.concat(vec![c, wh], 1);
    let xywh = em.g.mul(&xywh, &st);
    let sig = em.g.sigmoid(&scores);
    let out = em.g.concat(vec![xywh, sig], 1);

    let batch_dim = if opts.dynamic_batch { Dim::Sym("batch".into()) } else { Dim::Fixed(opts.batch as i64) };
    let model = Model {
        ir_version: ir_version(opts.opset),
        opset: opts.opset,
        producer: "yolo-burn".into(),
        graph_name: format!("yolo_{}", yolo_core::io::model_name(&cfg)),
        nodes: em.g.nodes,
        initializers: em.g.inits,
        inputs: vec![ValueInfo {
            name: input,
            dtype: FLOAT,
            dims: vec![batch_dim.clone(), Dim::Fixed(3), Dim::Fixed(opts.imgsz as i64), Dim::Fixed(opts.imgsz as i64)],
        }],
        outputs: vec![ValueInfo {
            name: out_name(&out),
            dtype: FLOAT,
            dims: vec![batch_dim, Dim::Fixed(4 + cfg.num_classes as i64), Dim::Fixed(a as i64)],
        }],
    };
    let mut model = model;
    rename_output(&mut model, &out);
    Ok(model.encode())
}

fn out_name(_internal: &str) -> String {
    "output0".to_string()
}

/// Make the final tensor's name the public `output0`.
fn rename_output(m: &mut Model, internal: &str) {
    for n in &mut m.nodes {
        for o in &mut n.outputs {
            if o == internal {
                *o = "output0".into();
            }
        }
        for i in &mut n.inputs {
            if i == internal {
                *i = "output0".into();
            }
        }
    }
}
