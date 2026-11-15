// SPDX-License-Identifier: AGPL-3.0-or-later
//! YOLOv8 / YOLO11 detection models on Burn.
//!
//! The architectures follow Ultralytics (AGPL-3.0); see the repository NOTICE.

pub mod blocks;
pub mod config;
pub mod decode;
pub mod io;
pub mod model;

pub use config::{Scale, Version, YoloConfig};
pub use model::{RawOutput, Yolo};
