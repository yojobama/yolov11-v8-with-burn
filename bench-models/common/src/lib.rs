//! Shared helpers of the cross-model benchmarks: device, timing, reference comparison, and the GPU's clock and VRAM
//! (read from sysfs, because the shader clock varies with power state and a run is only comparable when it is known).
use burn::prelude::*;
use std::time::Instant;

/// The Vulkan device, optionally with f16 as the float dtype (`dtype` = "f16") like the YOLO benchmarks.
pub fn device(dtype: &str) -> Device {
    // each build (stock / patched) and dtype gets its own CubeCL environment, i.e. its own tuning database and kernel
    // cache: tuned choices must not leak between the two stacks (the tuner sets differ)
    {
        use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
        let mut cfg = CubeClRuntimeConfig::from_current_dir().override_from_env();
        let build = std::env::var("BENCH_BUILD").unwrap_or_else(|_| "unknown".into());
        cfg.environment.name = format!("bench-{build}-{dtype}");
        CubeClRuntimeConfig::try_set(cfg);
    }
    let mut device = Device::vulkan(Default::default());
    if dtype == "f16" {
        device.configure(burn::tensor::FloatDType::F16).expect("f16 is not available");
    }
    device
}

/// Every float parameter of `module` cast to f16 (the models are exported and stored in f32).
pub fn to_f16<M: burn::module::Module>(module: M) -> M {
    use burn::module::{ModuleMapper, Param};
    struct Cast;
    impl ModuleMapper for Cast {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            param.map(|t| t.cast(burn::tensor::FloatDType::F16))
        }
    }
    module.map(&mut Cast)
}

/// Little-endian f32 file.
pub fn read_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn sysfs(pattern_dir: &str, file: &str) -> Option<String> {
    for card in std::fs::read_dir(pattern_dir).ok()?.flatten() {
        let p = card.path().join(file);
        if let Ok(s) = std::fs::read_to_string(&p) {
            return Some(s.trim().to_string());
        }
    }
    None
}

/// Current shader clock in MHz (hwmon `freq1_input`).
pub fn sclk_mhz() -> Option<f64> {
    for card in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let hw = card.path().join("device/hwmon");
        for h in std::fs::read_dir(hw).ok()?.flatten() {
            if let Ok(s) = std::fs::read_to_string(h.path().join("freq1_input")) {
                return s.trim().parse::<f64>().ok().map(|hz| hz / 1e6);
            }
        }
    }
    None
}

/// VRAM in use, MiB.
pub fn vram_used_mib() -> Option<f64> {
    sysfs("/sys/class/drm", "device/mem_info_vram_used")?.parse::<f64>().ok().map(|b| b / 1048576.0)
}

/// Forces the computation of `t` and its readback (a scalar reduction, so large outputs cost nothing extra).
pub fn force<const D: usize>(t: Tensor<D>) -> f32 {
    let d = t.cast(burn::tensor::FloatDType::F32).max().into_data();
    std::hint::black_box(d.to_vec::<f32>().map(|v| v[0]).unwrap_or(0.0))
}

/// Polls the shader clock every 20 ms on a thread until [`ClockSampler::finish`], which returns its 90th percentile in MHz.
pub struct ClockSampler {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: std::thread::JoinHandle<Vec<f64>>,
}

impl ClockSampler {
    pub fn start() -> Self {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::spawn(move || {
            let mut v = Vec::new();
            while !flag.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(c) = sclk_mhz() {
                    v.push(c);
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            v
        });
        Self { stop, handle }
    }

    pub fn finish(self) -> f64 {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut v = self.handle.join().unwrap_or_default();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // the loaded clock: the 90th percentile (samples taken while the GPU idles between short launches are low)
        v.get(v.len() * 9 / 10).copied().unwrap_or(0.0)
    }
}

pub struct Timing {
    pub sclk_mhz: f64,
    pub latency_ms_median: f64,
    pub latency_ms_min: f64,
    /// back-to-back launches, one synchronisation at the end (per iteration)
    pub throughput_ms: f64,
}

/// `f` once per iteration: median / min latency with a synchronisation after every call, and the mean time of
/// `iters` back-to-back calls with one synchronisation at the end.
pub fn measure<const D: usize>(mut f: impl FnMut() -> Tensor<D>, warmup: usize, iters: usize) -> Timing {
    for _ in 0..warmup {
        force(f());
    }
    // the back-to-back pattern fuses differently from the synchronised one: its kernels compile on first use, so run
    // it once before it is timed
    {
        let mut last = None;
        for _ in 0..iters.min(5) {
            last = Some(f());
        }
        force(last.unwrap());
    }
    let clock = ClockSampler::start();
    let mut lat = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        force(f());
        lat.push(t.elapsed().as_secs_f64() * 1e3);
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let t = Instant::now();
    let mut last = None;
    for _ in 0..iters {
        last = Some(f());
    }
    force(last.unwrap());
    let throughput_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
    Timing { sclk_mhz: clock.finish(), latency_ms_median: lat[lat.len() / 2], latency_ms_min: lat[0], throughput_ms }
}

/// `(max |a - b|, ||a - b|| / ||b||)`.
pub fn compare(got: &[f32], want: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), want.len(), "output length");
    let (mut max, mut num, mut den) = (0f32, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        max = max.max((g - w).abs());
        num += ((g - w) as f64).powi(2);
        den += (*w as f64).powi(2);
    }
    (max, (num / den.max(1e-30)).sqrt())
}

/// One JSON line on stdout: `build` ("stock" / "patched", from `BENCH_BUILD`) and the fields given.
pub fn report(fields: &[(&str, String)]) {
    let build = std::env::var("BENCH_BUILD").unwrap_or_else(|_| "unknown".into());
    let mut s = format!("{{\"build\":\"{build}\"");
    for (k, v) in fields {
        let quoted = v.parse::<f64>().is_err();
        if quoted {
            s += &format!(",\"{k}\":\"{v}\"");
        } else {
            s += &format!(",\"{k}\":{v}");
        }
    }
    println!("{s}}}");
}
