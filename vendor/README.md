# Locally patched dependencies

These are copies of crates.io releases, wired in through `[patch.crates-io]` in the workspace `Cargo.toml`. The
patches live only in this repository; nothing here is pushed or proposed anywhere. Both crates are
MIT OR Apache-2.0 (license files kept alongside), which is compatible with this project's AGPL-3.0-or-later.
Every change is marked `Local patch (burn-test)` in the source.

| Crate | Version | Change |
|---|---|---|
| `burn-cubecl` | 0.23.0-pre.2 | **Bug fix**, `src/kernel/conv/im2col.rs`, `is_spatial_contiguous`: also check the batch stride. The pointwise (1x1) conv gradient paths flatten `[N, H, W, C]` to `[N*H*W, C]` using the row stride only, so a gradient that is a slice of a wider tensor (each level of the concatenated detection head) was read from the wrong rows for every batch item but the first. Input and weight gradients of the head's 1x1 output convs were wrong whenever autotune chose these kernels. Test: `crates/yolo-kernels/tests/conv_sliced_grad.rs`. |
| `cubek-matmul` | 0.4.0-pre.2 | **Opt-in feature**, `src/multi_level/definition/blueprint.rs`: `CUBEK_F32_STAGE=f16` (or `bf16`) lets f32 matmuls/convs on devices without TF32 round their inputs to f16 in shared memory and use the cooperative-matrix units with f32 accumulation (the TF32 trade-off with a 10-bit mantissa). Only the accelerated (cmma) candidates are affected; autotune still picks between them and the f32 kernels. |

To update Burn, drop the copies, bump the versions, and re-apply the two changes (or check whether upstream fixed them).
