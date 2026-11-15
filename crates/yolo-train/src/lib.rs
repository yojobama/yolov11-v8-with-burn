// SPDX-License-Identifier: AGPL-3.0-or-later
//! Detection loss (task-aligned assigner + CIoU + DFL + BCE), EMA, evaluation and the training loop.

pub mod ema;
pub mod eval;
pub mod loss;
pub mod predict;
pub mod train;
