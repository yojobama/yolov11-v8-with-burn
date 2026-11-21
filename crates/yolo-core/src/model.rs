// SPDX-License-Identifier: AGPL-3.0-or-later
use crate::blocks::*;
use crate::config::{Scale, Version, YoloConfig, make_divisible, py_round};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::interpolate::{Interpolate2d, Interpolate2dConfig};
use burn::nn::Identity;
use burn::prelude::*;

/// Layer description before width/depth scaling (mirrors the model YAMLs).
#[derive(Clone, Debug)]
enum Spec {
    Conv { c: usize, k: usize, s: usize },
    C2f { c: usize, shortcut: bool },
    C3k2 { c: usize, c3k: bool, e: f64 },
    Sppf { c: usize, k: usize },
    C2psa,
    Up,
    Cat,
}

/// (from, repeats, spec)
type Row = (Vec<isize>, usize, Spec);

fn table_v8() -> (Vec<Row>, [isize; 3]) {
    use Spec::*;
    let r = vec![
        (vec![-1], 1, Conv { c: 64, k: 3, s: 2 }),
        (vec![-1], 1, Conv { c: 128, k: 3, s: 2 }),
        (vec![-1], 3, C2f { c: 128, shortcut: true }),
        (vec![-1], 1, Conv { c: 256, k: 3, s: 2 }),
        (vec![-1], 6, C2f { c: 256, shortcut: true }),
        (vec![-1], 1, Conv { c: 512, k: 3, s: 2 }),
        (vec![-1], 6, C2f { c: 512, shortcut: true }),
        (vec![-1], 1, Conv { c: 1024, k: 3, s: 2 }),
        (vec![-1], 3, C2f { c: 1024, shortcut: true }),
        (vec![-1], 1, Sppf { c: 1024, k: 5 }),
        (vec![-1], 1, Up),
        (vec![-1, 6], 1, Cat),
        (vec![-1], 3, C2f { c: 512, shortcut: false }),
        (vec![-1], 1, Up),
        (vec![-1, 4], 1, Cat),
        (vec![-1], 3, C2f { c: 256, shortcut: false }),
        (vec![-1], 1, Conv { c: 256, k: 3, s: 2 }),
        (vec![-1, 12], 1, Cat),
        (vec![-1], 3, C2f { c: 512, shortcut: false }),
        (vec![-1], 1, Conv { c: 512, k: 3, s: 2 }),
        (vec![-1, 9], 1, Cat),
        (vec![-1], 3, C2f { c: 1024, shortcut: false }),
    ];
    (r, [15, 18, 21])
}

fn table_v11() -> (Vec<Row>, [isize; 3]) {
    use Spec::*;
    let r = vec![
        (vec![-1], 1, Conv { c: 64, k: 3, s: 2 }),
        (vec![-1], 1, Conv { c: 128, k: 3, s: 2 }),
        (vec![-1], 2, C3k2 { c: 256, c3k: false, e: 0.25 }),
        (vec![-1], 1, Conv { c: 256, k: 3, s: 2 }),
        (vec![-1], 2, C3k2 { c: 512, c3k: false, e: 0.25 }),
        (vec![-1], 1, Conv { c: 512, k: 3, s: 2 }),
        (vec![-1], 2, C3k2 { c: 512, c3k: true, e: 0.5 }),
        (vec![-1], 1, Conv { c: 1024, k: 3, s: 2 }),
        (vec![-1], 2, C3k2 { c: 1024, c3k: true, e: 0.5 }),
        (vec![-1], 1, Sppf { c: 1024, k: 5 }),
        (vec![-1], 2, C2psa),
        (vec![-1], 1, Up),
        (vec![-1, 6], 1, Cat),
        (vec![-1], 2, C3k2 { c: 512, c3k: false, e: 0.5 }),
        (vec![-1], 1, Up),
        (vec![-1, 4], 1, Cat),
        (vec![-1], 2, C3k2 { c: 256, c3k: false, e: 0.5 }),
        (vec![-1], 1, Conv { c: 256, k: 3, s: 2 }),
        (vec![-1, 13], 1, Cat),
        (vec![-1], 2, C3k2 { c: 512, c3k: false, e: 0.5 }),
        (vec![-1], 1, Conv { c: 512, k: 3, s: 2 }),
        (vec![-1, 10], 1, Cat),
        (vec![-1], 2, C3k2 { c: 1024, c3k: true, e: 0.5 }),
    ];
    (r, [16, 19, 22])
}

#[derive(Module, Debug)]
pub enum Layer {
    Conv(ConvBlock),
    C2f(C2f),
    Sppf(Sppf),
    C2psa(C2psa),
    Up(Interpolate2d),
    Cat(Identity),
}

/// One detection-head branch: two stages (each a list of ConvBlocks) and a 1x1 output conv.
#[derive(Module, Debug)]
pub struct Branch {
    pub s0: Vec<ConvBlock>,
    pub s1: Vec<ConvBlock>,
    pub out: Conv2d,
}

impl Branch {
    fn forward(&self, mut x: Tensor<4>) -> Tensor<4> {
        for l in self.s0.iter().chain(self.s1.iter()) {
            x = l.forward(x);
        }
        // fp8 training: the final convolution reads f16 (its gradient stays f16)
        if x.dtype() == burn::tensor::DType::F8E4M3 && x.device().is_autodiff() {
            x = yolo_kernels::storage_cast(x, false);
        }
        // Training: bias added by a custom op whose bias gradient uses a fast channel reduction (Burn's generic
        // reduce takes ~2 ms for the 80-channel class branch).
        match (&self.out.bias, x.device().is_autodiff()) {
            (Some(bias), true) => {
                let opts = burn::tensor::ops::ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
                let w = crate::blocks::match_dtype(self.out.weight.val(), &x);
                let y = burn::tensor::module::conv2d(x, w, None, opts);
                // mixed precision: the head output (and everything after it) is f32
                let y = if y.dtype() != bias.dtype() { y.cast(burn::tensor::FloatDType::F32) } else { y };
                yolo_kernels::channel_bias_add(y, bias.val())
            }
            _ => {
                // fp8 inference: the head's final convolution reads its input in the weight's dtype
                let x = if x.dtype() == burn::tensor::DType::F8E4M3 {
                    x.cast(burn::tensor::FloatDType::from(self.out.weight.dtype()))
                } else {
                    x
                };
                self.out.forward(x)
            }
        }
    }
}

#[derive(Module, Debug)]
pub struct Detect {
    pub cv2: Vec<Branch>,
    pub cv3: Vec<Branch>,
}

#[derive(Module, Debug)]
pub struct Net {
    pub layers: Vec<Layer>,
    pub detect: Detect,
}

/// Raw head output: box distributions and class logits over all anchors.
pub struct RawOutput {
    /// `[B, 4*reg_max, A]`
    pub boxes: Tensor<3>,
    /// `[B, nc, A]` (logits)
    pub scores: Tensor<3>,
    /// Feature map sizes (h, w) per level, strides 8/16/32.
    pub feat_hw: Vec<[usize; 2]>,
}

#[derive(Clone)]
pub struct Yolo {
    pub net: Net,
    pub cfg: YoloConfig,
    froms: Vec<Vec<isize>>,
    detect_from: [isize; 3],
    pub strides: [usize; 3],
}

impl Yolo {
    /// Per-layer input indices (`-1` = previous layer), parallel to `net.layers`.
    pub fn froms(&self) -> &[Vec<isize>] {
        &self.froms
    }

    /// Layer indices feeding the Detect head (P3, P4, P5).
    pub fn detect_from(&self) -> [isize; 3] {
        self.detect_from
    }

    /// Replace the network (e.g. with an EMA copy or one moved to another device).
    pub fn with_net(&self, net: Net) -> Self {
        Self { net, ..self.clone() }
    }

    pub fn new(cfg: YoloConfig, device: &Device) -> Self {
        let (rows, detect_from) = match cfg.version {
            Version::V8 => table_v8(),
            Version::V11 => table_v11(),
        };
        let (depth, width, maxc) = cfg.scale.multipliers(cfg.version);
        let scale_c = |c: usize| make_divisible((c.min(maxc)) as f64 * width, 8);
        let mut ch: Vec<usize> = vec![3];
        let mut layers = Vec::new();
        let mut froms = Vec::new();
        for (i, (from, rep, spec)) in rows.iter().enumerate() {
            let abs: Vec<usize> =
                from.iter().map(|&f| if f < 0 { (i as isize + f + 1) as usize } else { f as usize + 1 }).collect();
            // ch[0] is the image; layer j output is ch[j+1]. `-1` => previous layer output => ch[i].
            let c1 = ch[abs[0]];
            let n = if *rep > 1 { py_round(*rep as f64 * depth).max(1) } else { *rep };
            let (layer, c2) = match spec {
                Spec::Conv { c, k, s } => {
                    let c2 = scale_c(*c);
                    (Layer::Conv(ConvBlock::new(c1, c2, *k, *s, 1, true, device)), c2)
                }
                Spec::C2f { c, shortcut } => {
                    let c2 = scale_c(*c);
                    (Layer::C2f(C2f::new_c2f(c1, c2, n, *shortcut, device)), c2)
                }
                Spec::C3k2 { c, c3k, e } => {
                    let c2 = scale_c(*c);
                    let c3k = *c3k || matches!(cfg.scale, Scale::M | Scale::L | Scale::X);
                    (Layer::C2f(C2f::new_c3k2(c1, c2, n, c3k, *e, device)), c2)
                }
                Spec::Sppf { c, k } => {
                    let c2 = scale_c(*c);
                    (Layer::Sppf(Sppf::new(c1, c2, *k, device)), c2)
                }
                Spec::C2psa => (Layer::C2psa(C2psa::new(c1, n, device)), c1),
                Spec::Up => (
                    Layer::Up(Interpolate2dConfig::new().with_scale_factor(Some([2.0, 2.0])).init()),
                    c1,
                ),
                Spec::Cat => (Layer::Cat(Identity), abs.iter().map(|&a| ch[a]).sum()),
            };
            layers.push(layer);
            froms.push(from.clone());
            ch.push(c2);
        }
        let det_ch: Vec<usize> = detect_from.iter().map(|&d| ch[d as usize + 1]).collect();
        let detect = build_detect(&cfg, &det_ch, device);
        Self { net: Net { layers, detect }, cfg, froms, detect_from, strides: [8, 16, 32] }
    }

    pub fn forward(&self, x: Tensor<4>) -> RawOutput {
        self.forward_with(&self.net, x)
    }

    /// Forward through an explicit `net` (same structure as `self.net`); used by the ONNX exporter.
    pub fn forward_with(&self, net: &Net, x: Tensor<4>) -> RawOutput {
        let mut outs: Vec<Tensor<4>> = Vec::with_capacity(net.layers.len());
        let mut cur = if crate::blocks::amp_active(&x) { x.cast(burn::tensor::FloatDType::F16) } else { x };
        for (i, layer) in net.layers.iter().enumerate() {
            let from = &self.froms[i];
            let get = |f: isize, cur: &Tensor<4>, outs: &Vec<Tensor<4>>| -> Tensor<4> {
                if f == -1 { cur.clone() } else { outs[f as usize].clone() }
            };
            cur = match layer {
                Layer::Conv(l) => l.forward(cur),
                Layer::C2f(l) => l.forward(cur),
                Layer::Sppf(l) => l.forward(cur),
                Layer::C2psa(l) => l.forward(cur),
                Layer::Up(l) => l.forward(cur),
                Layer::Cat(_) => {
                    let ts: Vec<_> = from.iter().map(|&f| get(f, &cur, &outs)).collect();
                    Tensor::cat(ts, 1)
                }
            };
            outs.push(cur.clone());
        }
        let feats: Vec<Tensor<4>> = self.detect_from.iter().map(|&d| outs[d as usize].clone()).collect();
        let mut boxes = Vec::new();
        let mut scores = Vec::new();
        let mut feat_hw = Vec::new();
        for (i, f) in feats.into_iter().enumerate() {
            let [b, _, h, w] = f.dims();
            feat_hw.push([h, w]);
            let bx = net.detect.cv2[i].forward(f.clone());
            let sc = net.detect.cv3[i].forward(f);
            let bc = bx.dims()[1];
            let nc = sc.dims()[1];
            boxes.push(bx.reshape([b, bc, h * w]));
            scores.push(sc.reshape([b, nc, h * w]));
        }
        RawOutput { boxes: Tensor::cat(boxes, 2), scores: Tensor::cat(scores, 2), feat_hw }
    }
}

/// 1x1 output conv with a constant-initialised bias (as in the Ultralytics Detect head `bias_init`).
fn out_conv(c1: usize, c2: usize, bias: Vec<f32>, device: &Device) -> Conv2d {
    let mut c = Conv2dConfig::new([c1, c2], [1, 1]).init(device);
    c.bias = Some(burn::module::Param::from_tensor(Tensor::<1>::from_data(TensorData::new(bias, [c2]), device)));
    c
}

fn build_detect(cfg: &YoloConfig, ch: &[usize], device: &Device) -> Detect {
    let c2 = 16.max(ch[0] / 4).max(cfg.reg_max * 4);
    let c3 = ch[0].max(cfg.num_classes.min(100));
    let strides = [8usize, 16, 32];
    let cv2 = ch
        .iter()
        .map(|&x| Branch {
            s0: vec![ConvBlock::new(x, c2, 3, 1, 1, true, device)],
            s1: vec![ConvBlock::new(c2, c2, 3, 1, 1, true, device)],
            out: out_conv(c2, 4 * cfg.reg_max, vec![1.0; 4 * cfg.reg_max], device),
        })
        .collect();
    let cv3 = ch
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            // class bias: log(5 / nc / (640 / stride)^2), like Ultralytics
            let b = (5.0 / cfg.num_classes as f64 / (640.0 / strides[i] as f64).powi(2)).ln() as f32;
            (b, x)
        })
        .map(|(b, x)| match cfg.version {
            Version::V8 => Branch {
                s0: vec![ConvBlock::new(x, c3, 3, 1, 1, true, device)],
                s1: vec![ConvBlock::new(c3, c3, 3, 1, 1, true, device)],
                out: out_conv(c3, cfg.num_classes, vec![b; cfg.num_classes], device),
            },
            Version::V11 => Branch {
                s0: vec![ConvBlock::new(x, x, 3, 1, x, true, device), ConvBlock::new(x, c3, 1, 1, 1, true, device)],
                s1: vec![ConvBlock::new(c3, c3, 3, 1, c3, true, device), ConvBlock::new(c3, c3, 1, 1, 1, true, device)],
                out: out_conv(c3, cfg.num_classes, vec![b; cfg.num_classes], device),
            },
        })
        .collect();
    Detect { cv2, cv3 }
}
