// SPDX-License-Identifier: AGPL-3.0-or-later
//! ONNX export of YOLO models at selectable opsets.
//!
//! burn-onnx's exporter only targets opset 18 and cannot lower transposes, softmax, max or clamp, which
//! YOLO11's attention needs; so the graph is emitted directly from the model structure. BatchNorm is
//! folded into the preceding convolution.

mod emit;
mod graph;
mod proto;

pub use emit::{ExportOptions, export_onnx};

/// Opsets the emitter can target.
pub const MIN_OPSET: i64 = 11;
pub const MAX_OPSET: i64 = 24;
