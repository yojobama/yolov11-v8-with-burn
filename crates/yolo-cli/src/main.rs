// SPDX-License-Identifier: AGPL-3.0-or-later
use burn::prelude::*;
use burn::tensor::Distribution;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "yolo-burn", version, about = "YOLOv8/YOLO11 on Burn (Vulkan)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show the GPU backend and run a small matmul smoke test.
    Doctor,
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().cmd {
        Cmd::Doctor => doctor(),
    }
}

fn doctor() -> anyhow::Result<()> {
    let device = Device::vulkan(Default::default());
    println!("device: {device:?}");
    let a = Tensor::<2>::random([256, 256], Distribution::Default, &device);
    let b = Tensor::<2>::random([256, 256], Distribution::Default, &device);
    let sum: f32 = a.matmul(b).sum().into_scalar();
    println!("matmul ok, checksum = {sum}");
    Ok(())
}
