// SPDX-License-Identifier: AGPL-3.0-or-later
use anyhow::{Result, bail};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    V8,
    V11,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    N,
    S,
    M,
    L,
    X,
}

impl Scale {
    /// (depth, width, max_channels)
    pub fn multipliers(self, v: Version) -> (f64, f64, usize) {
        match (v, self) {
            (Version::V8, Scale::N) => (0.33, 0.25, 1024),
            (Version::V8, Scale::S) => (0.33, 0.50, 1024),
            (Version::V8, Scale::M) => (0.67, 0.75, 768),
            (Version::V8, Scale::L) => (1.00, 1.00, 512),
            (Version::V8, Scale::X) => (1.00, 1.25, 512),
            (Version::V11, Scale::N) => (0.50, 0.25, 1024),
            (Version::V11, Scale::S) => (0.50, 0.50, 1024),
            (Version::V11, Scale::M) => (0.50, 1.00, 512),
            (Version::V11, Scale::L) => (1.00, 1.00, 512),
            (Version::V11, Scale::X) => (1.00, 1.50, 512),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct YoloConfig {
    pub version: Version,
    pub scale: Scale,
    pub num_classes: usize,
    pub reg_max: usize,
}

impl YoloConfig {
    pub fn new(version: Version, scale: Scale, num_classes: usize) -> Self {
        Self { version, scale, num_classes, reg_max: 16 }
    }

    /// Parse names like `v8n`, `yolov8s`, `v11m`, `yolo11x`.
    pub fn parse(name: &str, num_classes: usize) -> Result<Self> {
        let n = name.to_lowercase();
        let n = n.trim_start_matches("yolo");
        let (ver, sc) = if let Some(r) = n.strip_prefix("v11").or(n.strip_prefix("11")) {
            (Version::V11, r)
        } else if let Some(r) = n.strip_prefix("v8").or(n.strip_prefix("8")) {
            (Version::V8, r)
        } else {
            bail!("unknown model '{name}' (expected v8n..v8x or v11n..v11x)");
        };
        let scale = match sc {
            "n" => Scale::N,
            "s" => Scale::S,
            "m" => Scale::M,
            "l" => Scale::L,
            "x" => Scale::X,
            _ => bail!("unknown scale '{sc}' in '{name}'"),
        };
        Ok(Self::new(ver, scale, num_classes))
    }
}

/// `make_divisible(x, 8)` as used when scaling channel widths.
pub fn make_divisible(x: f64, d: usize) -> usize {
    ((x / d as f64).ceil() as usize) * d
}

/// Python-style `round` (banker's rounding) used for depth scaling.
pub fn py_round(x: f64) -> usize {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 { (r - x.signum()) as usize } else { r as usize }
}
