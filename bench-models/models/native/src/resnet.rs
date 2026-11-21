use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig, MaxPool2d, MaxPool2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::prelude::*;
use burn::tensor::activation::relu;

fn conv(c1: usize, c2: usize, k: usize, s: usize, device: &Device) -> Conv2d {
    let p = k / 2;
    Conv2dConfig::new([c1, c2], [k, k])
        .with_stride([s, s])
        .with_padding(PaddingConfig2d::Explicit(p, p, p, p))
        .with_bias(false)
        .init(device)
}

fn bn(c: usize, device: &Device) -> BatchNorm {
    BatchNormConfig::new(c).init(device)
}

#[derive(Module, Debug)]
pub struct Bottleneck {
    c1: Conv2d,
    b1: BatchNorm,
    c2: Conv2d,
    b2: BatchNorm,
    c3: Conv2d,
    b3: BatchNorm,
    down: Option<(Conv2d, BatchNorm)>,
}

impl Bottleneck {
    fn new(cin: usize, width: usize, stride: usize, device: &Device) -> Self {
        let cout = width * 4;
        let down = (stride != 1 || cin != cout).then(|| (conv(cin, cout, 1, stride, device), bn(cout, device)));
        Self {
            c1: conv(cin, width, 1, 1, device),
            b1: bn(width, device),
            c2: conv(width, width, 3, stride, device),
            b2: bn(width, device),
            c3: conv(width, cout, 1, 1, device),
            b3: bn(cout, device),
            down,
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = relu(self.b1.forward(self.c1.forward(x.clone())));
        let y = relu(self.b2.forward(self.c2.forward(y)));
        let y = self.b3.forward(self.c3.forward(y));
        let skip = match &self.down {
            Some((c, b)) => b.forward(c.forward(x)),
            None => x,
        };
        relu(y + skip)
    }
}

#[derive(Module, Debug)]
pub struct BasicBlock {
    c1: Conv2d,
    b1: BatchNorm,
    c2: Conv2d,
    b2: BatchNorm,
    down: Option<(Conv2d, BatchNorm)>,
}

impl BasicBlock {
    fn new(cin: usize, cout: usize, stride: usize, device: &Device) -> Self {
        let down = (stride != 1 || cin != cout).then(|| (conv(cin, cout, 1, stride, device), bn(cout, device)));
        Self { c1: conv(cin, cout, 3, stride, device), b1: bn(cout, device), c2: conv(cout, cout, 3, 1, device), b2: bn(cout, device), down }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = relu(self.b1.forward(self.c1.forward(x.clone())));
        let y = self.b2.forward(self.c2.forward(y));
        let skip = match &self.down {
            Some((c, b)) => b.forward(c.forward(x)),
            None => x,
        };
        relu(y + skip)
    }
}

#[derive(Module, Debug)]
pub struct ResNet {
    stem: Conv2d,
    stem_bn: BatchNorm,
    pool: MaxPool2d,
    bottlenecks: Vec<Bottleneck>,
    basics: Vec<BasicBlock>,
    avg: AdaptiveAvgPool2d,
    fc: Linear,
}

impl ResNet {
    /// `depth` 18 (basic blocks) or 50 (bottlenecks).
    pub fn new(depth: usize, classes: usize, device: &Device) -> Self {
        let (layers, bottleneck): ([usize; 4], bool) = match depth {
            18 => ([2, 2, 2, 2], false),
            50 => ([3, 4, 6, 3], true),
            _ => panic!("ResNet depth 18 or 50"),
        };
        let widths = [64, 128, 256, 512];
        let (mut bottlenecks, mut basics) = (Vec::new(), Vec::new());
        let mut cin = 64;
        for (stage, (&n, &w)) in layers.iter().zip(&widths).enumerate() {
            for i in 0..n {
                let stride = if stage > 0 && i == 0 { 2 } else { 1 };
                if bottleneck {
                    bottlenecks.push(Bottleneck::new(cin, w, stride, device));
                    cin = w * 4;
                } else {
                    basics.push(BasicBlock::new(cin, w, stride, device));
                    cin = w;
                }
            }
        }
        Self {
            stem: conv(3, 64, 7, 2, device),
            stem_bn: bn(64, device),
            pool: MaxPool2dConfig::new([3, 3]).with_strides([2, 2]).with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).init(),
            bottlenecks,
            basics,
            avg: AdaptiveAvgPool2dConfig::new([1, 1]).init(),
            fc: LinearConfig::new(cin, classes).init(device),
        }
    }
}

impl crate::Classifier for ResNet {
    fn logits(&self, x: Tensor<4>) -> Tensor<2> {
        let mut x = self.pool.forward(relu(self.stem_bn.forward(self.stem.forward(x))));
        for b in &self.bottlenecks {
            x = b.forward(x);
        }
        for b in &self.basics {
            x = b.forward(x);
        }
        self.fc.forward(self.avg.forward(x).flatten::<2>(1, 3))
    }
}
