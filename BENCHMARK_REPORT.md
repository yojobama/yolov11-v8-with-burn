# Vulkan forward-pass benchmark & optimisation analysis

Branch `vulkan-forward-bench`, 2026-12-06. Machine: AMD RX 9060 XT (RDNA4/gfx1201),
Windows 11, **Adrenalin Vulkan driver 32.0.32015.7029** — *not* the Linux/Mesa-RADV stack the
README's numbers were taken on. The GPU is shared with a local LLM server (`llama-server`,
~29 GB resident), so absolute times drift with clock and contention; only interleaved, warm
comparisons on this machine are meaningful (README Round 31 makes the same point).

Method: `yolo-burn bench`, b8, 640 px, 1000 timed iterations after a 200-iteration warm-up
(`YOLO_WARMUP`, added on this branch), configs interleaved across both models. Two numbers per
path are reported:

- **bench (synced)** — what `yolo-burn bench` has always printed: one `into_scalar()` readback per
  iteration, so the GPU drains and idles between iterations.
- **GPU throughput (nosync)** — `YOLO_BENCH_NOSYNC=1` (added on this branch): the readback is
  skipped until the end, so the loop measures enqueue + GPU time with no per-iteration stall. This
  is the true steady-state forward cost and the right thing to compare against the README.

## 1. Baseline (current state, this machine)

YOLOv8n, b8, 640 px — ms/iter (img/s):

| path | bench (synced) | GPU throughput (nosync) | vs f32 default |
|---|---|---|---|
| f32 default | 29.5 (271) | 26.0 | 1.00x |
| f32 + `CUBEK_F32_STAGE=f16` | 15.1 (531) | 12.9 | **1.95x** |
| f16 (`--f16`) | 11.7 (686) | 9.7 | **2.52x** |
| fp8 (`--f16` + `YOLO_FP8=1`) | 9.2 (867) | 8.0 | **3.21x** |

YOLO11n, b8, 640 px:

| path | bench (synced) | GPU throughput (nosync) | vs f32 default |
|---|---|---|---|
| f32 default | 25.3 (316) | 22.2 | 1.00x |
| f32 + `CUBEK_F32_STAGE=f16` | 15.9 (504) | 13.7 | **1.59x** |
| f16 (`--f16`) | 12.2 (655) | 10.2 | **2.07x** |
| fp8 (`--f16` + `YOLO_FP8=1`) | 10.3 (778) | 9.0 | **2.46x** |

**Reconciliation with the README (Linux/RADV):** the nosync numbers land within ~5-9 % of the
README's f32/f16/fp8 forwards (README f16 v8n 9.6 ms vs 9.7 ms here; f32 24.5 vs 26.0; fp8 v8n
7.6-7.7 vs 8.0; fp8 v11n 8.0-8.3 vs 9.0). So the Vulkan backend performs as documented. The gap is
on the *measurement* side: on Linux the per-iteration readback is cheap, so README's synced numbers
≈ GPU throughput; on Windows/WDDM the same readback costs **1.2-3.5 ms/iter, so the synced `bench`
number runs ~13-21 % above true GPU throughput**, which is why `bench` reads higher here. A register-only WMMA micro-benchmark
(`wmma_rate`) confirms the hardware reaches its documented rate once warm (53.9 TFLOP/s f16,
99.8 e4m3, vs the README's 52.6/103) — the first cold run read only 34/74, i.e. the GPU was at a
low clock state.

## 2. Where the forward time goes

Kernel mix per v8n f16 forward (CubeCL dispatch log + profiler; the profiler serialises every launch
so its *times* are inflated and only the *counts/shares* below are meaningful):

- ~50-60 convolution launches: `MatmulEntry` (implicit-GEMM) plus a handful of `DirectConv2dKernel`
  (the 3-channel first layer and other narrow convs)
- ~60 `ElemwiseFuse` — BatchNorm+SiLU is **already one fused kernel per block** (burn-fusion merges
  the two records), plus concats, residual adds and the first layer
- ~30 `CopyKernelPack`/`CopyKernel` (small layout/weight packs, ~3 µs each) and a few pool/upsample/reduce

Convolution GEMMs are the dominant cost — README Round 23 measured 47 % of GPU time for them in a
*training* step, and a forward-only pass is more GEMM-heavy (the backward's elementwise is absent);
the rest is elementwise (fused BN+SiLU, concat) and layout copies. Round 17 put the ceiling for
eliminating *all* concat copies at ~1.0 ms for v8n. The GEMMs are latency-bound, not bandwidth-bound
(README Round 28/30): halving operand bytes gains ≤ 5 %, and the load and math phases are serialised.

## 3. Findings

1. **The f32 default forward leaves ~2x on the table.** RDNA4 has no TF32 and CubeCL does not use
   the matrix units for f32 GEMM inputs, so the default path runs convolutions on the scalar FMA
   units. `CUBEK_F32_STAGE=f16` (round conv inputs to f16 in shared memory, accumulate f32) recovers
   ~1.95x (v8n) / 1.59x (v11n); `--f16` and fp8 recover more. This is the single biggest lever and
   it is an existing, opt-in knob — the default `bench`/`predict`/`val` path does not use it.
2. **fp8 inference is the fastest path** (3.2x / 2.5x over f32 default) and is already implemented
   (`YOLO_FP8=1`). It needs an f16 device (see finding 5 for v11n).
3. **`CUBEK_F32_STAGE=e4m3` is a no-op on this driver.** It read 30.3 ms (≈ f32 default); the
   Adrenalin driver does not report an e4m3 cooperative-matrix configuration with f32 accumulation,
   so `f32_reduced_stage` returns `None` and it falls back to f32. (Round 23 measured 12.5 ms on
   Linux/RADV, which does report it.) `bf16` staging works but is slower than `f16` (19.8 vs 15.1 ms).
4. **Per-iteration sync adds 1.2-3.5 ms/iter on Windows (~13-21 % of the synced forward).** nosync
   is consistently faster than synced. The real `val`/`predict` pipeline syncs once per batch
   (the readback is needed for CPU-side NMS), so it also idles the GPU during readback + NMS +
   next-batch enqueue; pipelining could hide most of that.
5. **v11n fp8 inference panics on an f32 device** (reproduced, not a regression): `C2psa::forward`
   casts its input to f16 and re-enters the plain inference path, whose `ConvBlock::forward` calls
   `self.conv.forward(x)` with **no dtype-matching fallback** (only the training path has
   `half_conv`). With `YOLO_FP8=1` alone the device is f32, so C2psa's weights are f32 and
   `conv2d(f16 input, f32 weight)` fails. v8n has no C2psa, so only v11n breaks. It works with
   `--f16` (f16 device → f16 weights). The C2psa fp8 code is unchanged since Round 27, whose v11n
   fp8 numbers came from `val --half` (an f16 device) — so this is a latent gap, not a regression.
6. **`CUBEK_F32_STAGE=e4m3` was not isolated in the autotune database** (`configure_cubecl` only
   split f16/bf16), so an e4m3 run would share — and re-tune — the default f32 database. Fixed on
   this branch (one-line). Moot for speed on this driver (finding 3) but correct on Linux.
7. **GPU clock/contention dominates absolute reproducibility.** The same config read 25.4-29.5 ms
   (f32) and 8.7-10.1 ms (fp8) across the session depending on clock state and llama-server. All
   conclusions here are from interleaved warm runs.

## 4. Improvement opportunities, with estimated uplift

| # | improvement | status | est. forward uplift | evidence |
|---|---|---|---|---|
| 1 | Use **fp8** inference (`--f16` + `YOLO_FP8=1`) instead of f32 default | exists, works | **3.2x (v8n) / 2.5x (v11n)** | measured above |
| 2 | Use **f16** (`--f16`) instead of f32 default | exists, works | **2.5x (v8n) / 2.1x (v11n)** | measured above |
| 3 | **`CUBEK_F32_STAGE=f16`** for the f32 path (keeps f32 activations/BN, f16 GEMM inputs) | exists (env knob) | **1.95x (v8n) / 1.6x (v11n)** | measured above |
| 4 | **GEMM load/math overlap** (double-buffered or producer/consumer conv GEMM; the convs use the single-stage `simple_sync` loop) | open, hard | **up to ~20 %** (theoretical ceiling; GEMM is 50-60 % of forward and Round 30 measured load+math serialised with a ~40 % max gain; prior register-prefetch attempt regressed 5-10 %) | README R22/24/30 |
| 5 | **Eliminate concat copies** (producers write straight into the concat slice) | open, hard | **~5-10 %** (Round 17 measured the no-concat-copy ceiling at ~1.0 ms for v8n) | README R17 |
| 6 | **Pipeline inference** (overlap next batch's forward with this batch's readback + NMS) or cheaper sync | partly open | **~13-21 % of the synced forward** on Windows (1.2-3.5 ms/iter); also recovers GPU idle in `val`/`predict` | measured (sync vs nosync) |
| 7 | **Fix v11n fp8 on an f32 device** (give the inference `ConvBlock` the training path's dtype fallback, or cast C2psa's weights to f16) | bug | unblocks v11n's fastest path (currently panics; 2.5x once fixed) | reproduced |
| 8 | Isolate `e4m3` staging autotune DB | **fixed this branch** | correctness only (e4m3 staging is a no-op on this driver) | code |

Items 1-3 need no new code — they are existing paths the default commands do not use. The realistic
*new* engineering wins are 4 and 5, both hard (kernel-infrastructure changes in the vendored
cubek/burn-cubecl); 6 is a pipeline change; 7 is a small bug fix in the (paused) fp8 area.

## 5. Code changes on this branch

- `crates/yolo-cli/src/main.rs`: `YOLO_WARMUP` (warm-up iterations), `YOLO_BENCH_CHUNK=n`
  (per-chunk means, for clock-ramp curves), `YOLO_BENCH_NOSYNC=1` (GPU-throughput measurement).
  These are measurement aids; they do not change the model.
- `crates/yolo-kernels/src/lib.rs`: isolate the `e4m3` f32-staging autotune database (finding 6).
- `scripts/bench_forward.sh`: the baseline sweep harness used for the tables above.

No model or kernel behaviour was changed.
## Item 4 (GEMM load/MMA overlap): phase 1 result

`CUBEK_CONV_DOUBLE_BUFFER=1` adds the `DoubleBufferCyclic` conv candidates to autotune. Measured on a fresh autotune DB, f16, nosync, 1000 iters, 2 interleaved rounds:

| model | single-stage | + double-buffer candidates |
|---|---|---|
| v8n | 8.4 ms | 8.4 ms |
| v11n | 8.8 ms | 8.8 ms |

No change: autotune does not select them (more kernels are compiled, 366 vs 338), so no uplift from this route. Phases 2 (hoisting the im2col m-decode) and 3 (producer/consumer planes) were not attempted.

## Implementation results (branch `vulkan-forward-all`)

Batch 8, 640 px, nosync (GPU throughput), 1000 iters after 300 warmup; baseline = `vulkan-forward-bench`.

| item | branch | result |
|---|---|---|
| 7 fp8 on f32 device | `fix/v11n-fp8-device` | v11n `YOLO_FP8=1` no longer panics; f16 device enabled automatically (7.8 ms merged) |
| 5 conv-fed concat | `feat/conv-fed-cat` | f16 forward v8n 8.5 -> 7.1 ms (-16%), v11n 8.8 -> 7.6 ms (-14%); f32 -4.5%. `YOLO_CAT_INFER=0` turns it off |
| 6 pipelined inference | `feat/infer-pipeline` | The cost is the mapped-staging readback (~24 ms/batch on this driver), not the sync. Readback + NMS on worker threads, 3 batches in flight: detect loop v8n f16 36 -> 11-13 ms/batch, f32 36 -> 26 ms (GPU-bound). Identical detections to sequential. `YOLO_EVAL_PIPELINE=0` turns it off |
| 4 GEMM overlap | `feat/gemm-overlap` | Phase 1 negative (no gain). Phase 2: hoist ceiling measured at 0% end to end, so not built. Phase 3 dropped (see below) |

Joint test: merged build clean; yolo-core and yolo-kernels tests pass except two `conv_tiling` tests that fail identically on the baseline (32 KB shared-memory budget rejects some tilings). End-to-end val/predict run; the one-epoch synthetic model has mAP 0, so detection quality was not exercised, only equivalence of the pipelined and sequential paths.

### Item 4, phase 2 (m-decode hoist): ceiling measured, not implemented

`CUBEK_NO_DECODE=m` removes the im2col m decode entirely (wrong data, timing only; the switch is part of the kernel cache name). That is an upper bound for any hoist. Whole-network forward, b8 640 px, nosync, 1000 iters, 2 interleaved rounds, fresh autotune DB per variant:

| path | model | decode on | m decode removed |
|---|---|---|---|
| f16 | v8n | 8.5 / 8.5 ms | 8.5 / 8.5 ms |
| f16 | v11n | 9.3 / 8.9 ms | 8.8 / 8.9 ms |
| fp8 | v8n | 6.9 / 7.0 ms | 7.0 / 7.0 ms |
| fp8 | v11n | 7.8 / 7.8 ms | 7.8 / 7.8 ms |

No end-to-end change even with the decode free, so a hoist cannot help the forward pass. The earlier 10 % was one layer (64->64 3x3 at 128 px). Phase 3 (producer/consumer planes) was also dropped: it was meant to build on the hoisted loader, and the same measurement shows the loader's index math is not what limits whole-network time.

## Comparison with Ultralytics, gaps and mitigations (2026-12-08)

Ultralytics could not be re-run here: WSL's PyTorch is an NVIDIA CUDA build and cannot use the RX 9060 XT. The Ultralytics side is the README's same-GPU Linux ROCm measurement (`scripts/bench_torch.py`: f32, eval mode, no BatchNorm fusion, no fp16, synchronised once at the end of the loop). yolo-burn is today's merged build on Windows/Adrenalin, with other GPU processes (ollama, python) running: absolute times were about 20% slower than quieter runs earlier the same day, so read the ratios, not the milliseconds. Batch 8, 640 px; `nosync` is the like-for-like column.

| forward | Ultralytics f32 | yolo-burn f32 | f32 + `CUBEK_F32_STAGE=f16` | f16 | fp8 |
|---|---|---|---|---|---|
| v8n nosync | 14.1-14.4 ms | 22.9 (**1.6x slower**) | 10.7 (1.3x faster) | 8.8 (1.6x) | 7.2 (2.0x) |
| v11n nosync | 18.6-20.4 ms | 19.3 (parity) | 11.3 (1.7x) | 7.7 (2.4x) | 7.8 (2.4x) |
| v8n synced (`bench` default) | | 25.0 | 12.1 | ~11.2 | 10.0 |
| v11n synced | | 22.0 | 13.5 | 13.8 | 9.6 |

Training step, AMP, b8 (`CUBEK_F32_STAGE=f16 YOLO_AMP=1`): v8n 30.6 ms vs Ultralytics AMP 47.0 (1.5x faster); v11n 38.4 vs 59.6 (1.55x). The README measured 28.1 and 31.7 ms on a quieter Linux run.

Batch 1 (no Ultralytics reference exists): v8n f32 10.0 / f16 5.2 / fp8 4.1 ms synced, 4.8 / 3.8 / 2.6 nosync; v11n 8.9 / 7.5 / 5.7 synced.

### Gaps
1. **v8n strict-f32 forward is 1.6x slower than PyTorch.** v11n is at parity. In a profile, 64% of GPU time is the implicit-GEMM convolutions, which on f32 run on plain FMA kernels (RDNA4 has no f32 matrix units). v8n is the more 3x3-heavy network. PyTorch's algorithm choice (MIOpen) was not profiled, so the cause on its side is a hypothesis.
2. **Cold start.** A fresh autotune plus kernel compile takes 95-136 s for training (README), against 11-34 s for Ultralytics' first epoch; today's first v8n training run took 3 min wall. Cached starts are 7-8 s.
3. **val/predict readback and NMS.** The decoded output is 22.5 MB per batch of 8; reading it through the mapped staging buffer takes ~24 ms (14x a host memcpy) and NMS runs on one CPU thread. Item 6 hides this by overlapping; it does not remove it. Ultralytics' NMS runs on the GPU. No val/predict wall-time comparison exists.
4. **Batch-1 latency is launch-bound** (~376 launches per v8n forward, of which 144 elementwise fusions and 68 layout copies). Not comparable to Ultralytics without a measurement.
5. **Precision.** The fast columns are f16/fp8, Ultralytics is f32; the speed-ups are not iso-accuracy. fp8 accuracy on a trained model was not measured here (only synthetic weights).

### Mitigations
1. f32: make the f32-stage-f16 path the inference default when the user accepts ~1e-3 relative error (already 1.3x faster than Ultralytics); a Winograd F(2x2,3x3) candidate for strided-1 3x3 f32 convs (2.25x fewer multiplies); the pre.3 CubeK matmul with register-held next stage (see below).
2. Cold start: ship a per-GPU autotune database and persistent kernel cache; run the first autotune at a lower level; pre.3 plans an untuned key's run order once and stops races on patience (#2223, #6644).
3. val/predict: threshold or top-k compaction on the GPU before readback (22.5 MB to a few KB), then NMS on a small tensor; this removes the staging copy instead of hiding it.
4. Latency: fewer launches (fold the 68 layout copies and the elementwise chains), command-buffer replay for fixed shapes.
5. Measure mAP of fp8/f16 on a trained model before presenting those columns as equivalent.

### Library update (cubecl 0.12.0-pre.3, burn 0.23.0-pre.3, cubek 0.4.0-pre.3)
Upstream release notes with performance relevance: CubeK "hypercube races its default box with the next stage held in registers" (#1315, #1251), the convolution moved to the tile DSL (#1174, #1280, with grouped and strided-data-backward support), split-K slot merge (#1306), memory-pool rewrite (#2317, #2241), fused concat acceleration (#6618), conv bias-gradient speedup (#6394), AMD matmul codegen (#6679), autotune ranking by predicted time (#6644). Breaking: autotune moves from cubek to burn-cubecl (#6633), CubeK matmul restructured (#1271), profiling logger and tracing feature removed (#6631, #2311).
Size of the change, pristine pre.2 vs pre.3 (line-ending differences ignored): cubek-matmul 95 files, cubecl-core 88, cubecl-runtime 130, cubecl-ir 34, burn-cubecl 54, burn-cubecl-fusion 41, cubecl-wgpu 24, cubek-convolution 22. My local patches touch few files, and 32 of them overlap upstream changes: cubecl-wgpu `stream.rs`, `schedule.rs`, `server.rs`, `mod.rs` (the barrier and pin patches), cubecl-spirv `compiler.rs`, cubecl-core `frontend/mod.rs`, cubek-convolution `launch/{base,strategy}.rs` and `backward_weight/split.rs`, nine burn-cubecl files (the conv `tune.rs` x3, `conv/mod.rs`, `im2col.rs`, `ops/tensor.rs`, ...), four burn-cubecl-fusion files (fp8 fuse types), burn-std/-backend/-tensor fp8 arms.

## Compile-time profile (pre.3, v8n f16 batch 8, cold start)

Measured from the compilation records CubeCL keeps in its environment database (`records/v1/compilation`, `compilation_batch`, decoded with a small CBOR reader), plus `CUBECL_COMPILE_STATS=1` (local cubecl-wgpu patch: driver module/pipeline time and wall time per `compile_queued`).

| Quantity | Value |
|---|---|
| Cold `compile_pass(forward)` | 68-71 s at every autotune level (minimal / balanced / extensive), 215 kernels; warm: 0.06 s |
| Kernel compile CPU time, summed | 44.3 s for 234 kernels (mean 189 ms, max 1.8 s) |
| Kernel compile wall time | 5.9 s (40 batches, up to 12 threads): the parallel loader works |
| Driver module + pipeline creation | 10-60 ms in total: not a factor |
| Compile CPU by family | `RowMajorGlobalPartitionMatmul` 148 kernels 32.5 s; double-buffered conv (`Buffered`) 24 kernels 10.8 s; everything else < 1 s |
| Time between compile batches | about 60 s of the 71 s: a dozen single-kernel batches 2.5-5.6 s apart, then four batches of 28-63 kernels each after a ~7 s gap |

Reading: compilation itself is not the cold-start cost (6 s of wall); the time is spent *before* kernels are queued, in the autotune candidates. Candidate durations in the autotune log: `conv_im2col_1x1` 43 runs, 26 s; `unit-registers-matmul` 204 runs, 7 s; the `cube-staged` and `hypercube-last-arrival` matmul families enumerate over 6,000 candidates that are all declined or slower. Winners over v8n's decisions: 42 of 43 convolution decisions went to `simple_sync_cmma_*` (implicit GEMM), 1 to `conv_direct`; the `conv_im2col_*` candidates won none; all 17 matmul decisions went to `unit-registers-matmul`.

`CUBECL_TUNE_SKIP=conv_im2col_1x1,conv_im2col_gather` (local patch in the conv forward tune set; the named candidates refuse at once) was measured cold:

| Model | Cold compile pass | Steady-state forward (nosync, b8) |
|---|---|---|
| v8n f16 | 69 s -> 32.7 s (-53%) | 7.0 ms (baseline 7.1-7.3) |
| v11n f16 | 80.7 s -> 63.0 s (-22%) | 7.8 ms vs 7.6 ms (single runs) |

It stays opt-in: the effect on v11n is smaller and the 2.6% slower steady state is within the noise of one run but not shown to be free. Not done: a default skip list, pruning the matmul families, a persistent driver pipeline cache (the driver build is already negligible, so it would not help).

## Graph replay (pre.3 software graph) at batch 1

`YOLO_BENCH_GRAPH=1` captures the forward and replays it. Capture works for elementwise and single-convolution closures but fails for the v8n forward: "No room for 1024000 bytes in the memory held, and no page may be added (a graph capture is recording: plan the same work first)", i.e. the recording allocates a 1 MB buffer (the P3 class output) that the planning runs did not, with or without `YOLO_CAT_INFER` / `YOLO_BN_FUSED_STATS`. No replay speed-up is therefore measured. At batch 1 the eager loop is 4.4 ms nosync for about 250 launches (about 17 us each); enqueue time equals total time, so the host is blocked on queue backpressure and the loop looks GPU-side bound.

## Cold start, second pass: the time is device probes (items 2 and 4)

Timing every step of the matmul tuner's candidate planning (`CUBECL_COMPILE_STATS=1`) showed the cold `compile_pass` is almost entirely **throughput probes**, not candidate lists, compilation or the matmul families: `Predictor::priority_of` -> `Peaks::measured` runs cubecl-std's device probes (memory at each footprint class, cache, shared memory, vector and matrix rate, cube rate per cube size, launch overhead) on first use, each 2.5-5 s because the sampler warms up to a plateau (up to 2 s) and then samples; summed they are about 68 s of the 68-71 s pass, on one thread, on the GPU (so they cannot be overlapped with each other). Their results only order and bound the autotune candidates, and are stored in the database, so a warm start never pays. Skipping the `cube-staged` and `hypercube-last-arrival` families (item 2 as first planned) changes nothing: those cost 0.00 s, they decline cheaply.

Two opt-in switches, measured as total process wall time of a cold `bench` (v8n / v11n f16, batch 8, nosync, fresh database):

| Setting | v8n | v11n |
|---|---|---|
| default | 115 s | 133 s |
| `CUBECL_NO_PROBE=1` (no probing for candidate order) | 67 s | |
| `CUBECL_PROBE_SCALE=0.1` (probe time budgets x0.1) | 62 s | |
| both | 37 s | 47 s |

Steady-state forward with the databases each setting produced, run warm and interleaved (3 rounds): 7.2-7.4 ms for all four on v8n; v11n 7.8 ms in both cold runs. The remaining 37-47 s is autotune racing and kernel compile. Stays opt-in (not made the default): set `CUBECL_NO_PROBE=1 CUBECL_PROBE_SCALE=0.1` for a first run. Item 4 (parallel planning) turned out to be moot: the single-threaded planning is the probes, which are GPU-bound; the candidate planning itself (list, prepare, estimate) is under 0.1 s in total. Lowering `CUBECL_AUTOTUNE_LEVEL` does not help either (minimal 40 s, balanced 39 s cold, and minimal costs ~1.3 ms steady state): the rest is GPU-bound racing and compilation, not something to parallelise.

## Current state vs Ultralytics (2026-12-10, merged pre.3 build, uncontended)

main (cubecl 0.12.0-pre.3 / burn 0.23.0-pre.3 / cubek 0.4.0-pre.3 plus the vendored patches, GPU NMS compaction), Windows/Adrenalin, local LLM server stopped. Ultralytics cannot run on this GPU (its PyTorch build here is CUDA-only), so the Ultralytics column is the README's same-GPU Linux ROCm measurement (f32, eval mode, no fp16, synchronised at the end of the loop). yolo-burn is measured with `YOLO_BENCH_NOSYNC=1` (the like-for-like column), batch 8, 640 px, two rounds of 800 iterations after warm-up (`scripts/bench_ultralytics.sh`); the two rounds agree within 0.3 % in every config.

An earlier run of the same sweep on 2026-12-09, with the LLM server running, read v8n f32 33.9 ms (vs 23.3 ms here) and v8n f32+stage16 20.7/13.9 ms: f32 is the contention-sensitive path, f16/fp8 were unaffected. The table below is the uncontended run.

**The like-for-like (f32 vs f32) comparison — the headline:**

| forward, nosync | Ultralytics f32 | yolo-burn f32 | result |
|---|---|---|---|
| v8n | 14.1-14.4 ms | 23.3 ms | **1.63x slower** |
| v11n | 18.6-20.4 ms | 19.8 ms | **parity** |

f32 + `CUBEK_F32_STAGE=f16` (f32 activations/BN, f16 GEMM inputs, f32 accumulate): v8n 10.8 ms (1.32x faster than Ultralytics f32), v11n 11.6 ms (1.66x faster).

f16/fp8 vs Ultralytics f32 are **not** iso-accuracy comparisons; shown for completeness:

| forward, nosync | f16 | vs Ultralytics f32 | fp8 | vs Ultralytics f32 |
|---|---|---|---|---|
| v8n | 7.1 ms | 1.99x faster | 6.2 ms | 2.28x faster |
| v11n | 7.6 ms | 2.45x faster | 7.1 ms | 2.62x faster |

Train step, AMP (`CUBEK_F32_STAGE=f16 YOLO_AMP=1`): v8n 31.0 ms (1.52x faster than Ultralytics AMP 47.0), v11n 37.5 ms (1.59x faster than 59.6).

f16 forward speed-ups vs the 2026-12-08 table: v8n 1.6x -> 2.0x, v11n 2.4x -> 2.45x; fp8 v8n 2.0x -> 2.28x. The train step is a little above the 2026-12-08 numbers (31.0 vs 30.6, 37.5 vs 38.4 ms). The detect path is no longer readback-bound at the old scale: the confidence compaction before the readback (GPU NMS stage 1) cut the sequential f16 detect ~3x.
