// SPDX-License-Identifier: AGPL-3.0-or-later
use anyhow::{Context, Result, bail};
use image::{RgbImage, imageops::FilterType};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// A ground-truth box in pixel xyxy of whatever image it is attached to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Label {
    pub cls: usize,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// An image together with its labels.
pub struct Sample {
    pub img: RgbImage,
    pub labels: Vec<Label>,
}

#[derive(Deserialize)]
struct RawYaml {
    path: Option<String>,
    train: Option<String>,
    val: Option<String>,
    names: serde_yaml_ng::Value,
}

/// Parsed `data.yaml`.
#[derive(Clone, Debug)]
pub struct DataConfig {
    pub train: PathBuf,
    pub val: PathBuf,
    pub names: Vec<String>,
}

impl DataConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let raw: RawYaml = serde_yaml_ng::from_str(&text).context("parsing data yaml")?;
        let base = match raw.path {
            Some(p) => {
                let p = PathBuf::from(p);
                if p.is_absolute() { p } else { path.parent().unwrap_or(Path::new(".")).join(p) }
            }
            None => path.parent().unwrap_or(Path::new(".")).to_path_buf(),
        };
        let names = match raw.names {
            serde_yaml_ng::Value::Sequence(s) => s.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
            serde_yaml_ng::Value::Mapping(m) => {
                let mut items: Vec<(usize, String)> = m
                    .iter()
                    .filter_map(|(k, v)| Some((k.as_u64()? as usize, v.as_str()?.to_string())))
                    .collect();
                items.sort();
                items.into_iter().map(|(_, n)| n).collect()
            }
            _ => bail!("`names` must be a list or a map"),
        };
        let train = base.join(raw.train.context("data yaml has no `train`")?);
        let val = base.join(raw.val.context("data yaml has no `val`")?);
        Ok(Self { train, val, names })
    }
}

pub struct YoloDataset {
    images: Vec<PathBuf>,
    /// number of classes; labels referencing others are rejected
    pub nc: usize,
}

fn label_path(img: &Path) -> PathBuf {
    let s = img.to_string_lossy();
    let replaced = match s.rfind("/images/") {
        Some(i) => format!("{}/labels/{}", &s[..i], &s[i + "/images/".len()..]),
        None => s.to_string(),
    };
    PathBuf::from(replaced).with_extension("txt")
}

impl YoloDataset {
    pub fn open(dir: &Path, nc: usize) -> Result<Self> {
        let mut images: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| matches!(p.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref(), Some("jpg" | "jpeg" | "png")))
            .collect();
        images.sort();
        if images.is_empty() {
            bail!("no images found in {}", dir.display());
        }
        Ok(Self { images, nc })
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }
    pub fn image_path(&self, i: usize) -> &Path {
        &self.images[i]
    }

    /// Read labels (normalised `cls cx cy w h`) converted to pixel xyxy of a `w`x`h` image.
    pub fn read_labels(&self, i: usize, w: f32, h: f32) -> Result<Vec<Label>> {
        let p = label_path(&self.images[i]);
        let Ok(text) = std::fs::read_to_string(&p) else { return Ok(Vec::new()) };
        let mut out = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.is_empty() {
                continue;
            }
            if f.len() != 5 {
                bail!("{}:{}: expected 5 fields, got {}", p.display(), ln + 1, f.len());
            }
            let cls: usize = f[0].parse().with_context(|| format!("{}:{}: bad class", p.display(), ln + 1))?;
            if cls >= self.nc {
                bail!("{}:{}: class {cls} out of range (nc={})", p.display(), ln + 1, self.nc);
            }
            let v: Vec<f32> = f[1..].iter().map(|s| s.parse::<f32>()).collect::<Result<_, _>>().with_context(|| format!("{}:{}", p.display(), ln + 1))?;
            let (cx, cy, bw, bh) = (v[0] * w, v[1] * h, v[2] * w, v[3] * h);
            out.push(Label { cls, x1: cx - bw / 2.0, y1: cy - bh / 2.0, x2: cx + bw / 2.0, y2: cy + bh / 2.0 });
        }
        Ok(out)
    }

    /// Load an image resized so its long side is `size` (aspect kept), with labels scaled to match.
    pub fn load_resized(&self, i: usize, size: usize) -> Result<Sample> {
        let img = image::open(&self.images[i]).with_context(|| format!("opening {}", self.images[i].display()))?.to_rgb8();
        let (w, h) = (img.width() as f32, img.height() as f32);
        let mut labels = self.read_labels(i, w, h)?;
        let r = size as f32 / w.max(h);
        let img = if (r - 1.0).abs() > 1e-6 {
            image::imageops::resize(&img, ((w * r).round() as u32).max(1), ((h * r).round() as u32).max(1), FilterType::Triangle)
        } else {
            img
        };
        for l in &mut labels {
            l.x1 *= r;
            l.y1 *= r;
            l.x2 *= r;
            l.y2 *= r;
        }
        Ok(Sample { img, labels })
    }

    /// Letterbox into a `size`x`size` canvas (pad value 114), centred.
    pub fn load_letterbox(&self, i: usize, size: usize) -> Result<Sample> {
        let s = self.load_resized(i, size)?;
        Ok(letterbox(s, size))
    }
}

pub fn letterbox(s: Sample, size: usize) -> Sample {
    let mut canvas = RgbImage::from_pixel(size as u32, size as u32, image::Rgb([114, 114, 114]));
    let px = (size as u32 - s.img.width()) / 2;
    let py = (size as u32 - s.img.height()) / 2;
    image::imageops::replace(&mut canvas, &s.img, px as i64, py as i64);
    let labels = s
        .labels
        .into_iter()
        .map(|l| Label { cls: l.cls, x1: l.x1 + px as f32, y1: l.y1 + py as f32, x2: l.x2 + px as f32, y2: l.y2 + py as f32 })
        .collect();
    Sample { img: canvas, labels }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_path_swaps_images_for_labels() {
        assert_eq!(label_path(Path::new("/d/images/train/a.jpg")), PathBuf::from("/d/labels/train/a.txt"));
    }

    #[test]
    fn letterbox_centres_and_shifts_labels() {
        let img = RgbImage::from_pixel(100, 50, image::Rgb([0, 0, 0]));
        let s = Sample { img, labels: vec![Label { cls: 0, x1: 0.0, y1: 0.0, x2: 100.0, y2: 50.0 }] };
        let o = letterbox(s, 100);
        assert_eq!((o.img.width(), o.img.height()), (100, 100));
        assert_eq!((o.labels[0].y1, o.labels[0].y2), (25.0, 75.0));
        assert_eq!(o.img.get_pixel(0, 0).0, [114, 114, 114]);
        assert_eq!(o.img.get_pixel(50, 50).0, [0, 0, 0]);
    }
}

/// Letterbox a standalone image to `size`x`size`. Returns the canvas, the scale ratio and the (x, y) padding.
pub fn letterbox_image(img: &RgbImage, size: usize) -> (RgbImage, f32, (u32, u32)) {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let r = size as f32 / w.max(h);
    let resized = if (r - 1.0).abs() > 1e-6 {
        image::imageops::resize(img, ((w * r).round() as u32).max(1), ((h * r).round() as u32).max(1), FilterType::Triangle)
    } else {
        img.clone()
    };
    let pad = ((size as u32 - resized.width()) / 2, (size as u32 - resized.height()) / 2);
    let mut canvas = RgbImage::from_pixel(size as u32, size as u32, image::Rgb([114, 114, 114]));
    image::imageops::replace(&mut canvas, &resized, pad.0 as i64, pad.1 as i64);
    (canvas, r, pad)
}
