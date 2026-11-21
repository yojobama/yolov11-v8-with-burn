//! Native Burn definitions (torchvision architectures, random init) for the training benchmarks: ResNet-18/50 and
//! MobileNetV2. Real BatchNorm in training mode (batch statistics), so the full training graph is exercised.
pub mod mobilenet;
pub mod resnet;

use burn::prelude::*;

/// A classifier: images `[N, 3, H, W]` to logits `[N, classes]`.
pub trait Classifier {
    fn logits(&self, x: Tensor<4>) -> Tensor<2>;
}
