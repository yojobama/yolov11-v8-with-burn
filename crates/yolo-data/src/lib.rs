// SPDX-License-Identifier: AGPL-3.0-or-later
//! YOLO-format dataset loading, letterboxing, augmentation and a threaded batch loader.

pub mod augment;
pub mod dataset;
pub mod loader;
pub mod rng;
pub mod synth;

pub use dataset::{DataConfig, Label, Sample, YoloDataset};
pub use loader::{Batch, Loader, LoaderConfig};
