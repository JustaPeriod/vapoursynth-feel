# ArtCNN — notes

**Status: iterating** (ready for review; not merged yet). `core.vsfeel.Model` runs ArtCNN's networks from their ONNX files, with vs-mlrt's arguments: the C and R layouts with any number of blocks, 16, 32, 64, or 96 channels, and 1 to 4 (2x), 1 to 1, 3 to 2, or 3 to 3 planes. That is all 12 ONNX files of release 1.6.2. Plain Winograd is the default on every GPU; an opt-in `VK_KHR_cooperative_matrix` path (`VSFEEL_ARTCNN_COOPMAT=1`, up to 64 channels) works when the VapourSynth Vulkan core enables the extension.

Scoreboard — sustained 1080p screens (`1920x1080` `GRAYS` input, 20s runs after warmup, `requests=4`, `threads=4`, default settings, `dips=0` on every run):

| Model | Radeon 8060S (plain) | RTX 5070 Ti Laptop (plain) | RTX 5090 Desktop 500 W (plain) | Accuracy vs ORT FP32 (1080p / BBB) |
|---|---:|---:|---:|---|
| `C4F16` | 285.1 fps | 324.9 fps | 541.5 fps (host-bound) | 83.5 dB / 78.2 dB |
| `C4F32` | 110.2 fps | 133.4 fps | 414.6 fps | 85.4 dB / 79.9 dB |
| `R8F64` | 7.7 fps | 7.7 fps | 23.4 fps | 90.9 dB / 85.0 dB |

Peak 16-request VRAM screens on RTX 5070 Ti Laptop (`GRAY16` / `YUV444P16`, default cache budget):

| Model | 1080p | 2160p |
|---|---:|---:|
| `C4F16` | 0.3 GB (271 MiB) | 0.5 GB (527 MiB) |
| `C4F32` | 0.6 GB (655 MiB) | 1.1 GB (1169 MiB) |
| `R8F64` | 0.8 GB (832 MiB) | 1.2 GB (1267 MiB) |
| `R8F64_Chroma` | 0.8 GB (832 MiB) | 1.4 GB (1395 MiB) |

## Implementation

- **ONNX reader** (`src/filters/artcnn/onnx.cpp`): protobuf by hand, no dependency, and nothing of VapourSynth in it, so that a fuzzer can link it alone. It follows the graph from input to output and compares each node's inputs, attributes, and weight shapes. In both layouts every node needs the one before it, so only one order is possible and one pass is enough. Anything else is an error that names the node. Limits against hostile files: 64 MiB, 4096 nodes, 256 layers, and weights are copied only after their shape was accepted. Run on 2026-12-26 under ASan and UBSan without a finding: 1.4 million libFuzzer inputs, and 665,000 truncations, bit flips, and spliced files.
- **Weights** are float32 in the first and last layer and rounded to half once, after the Winograd transform. The filter's first version rounded them before it, too: on two real frames that was 3 dB closer to ONNX Runtime for `C4F16`, 2 dB further for `C4F16_DS` and `C4F32`, and the same on average over seven networks (79.6 against 79.7 dB).
- **Float planes go to the network as they are**, as in vs-mlrt, so float chroma is 0..1 here. `vsfeel/mlrt.py` is the backend class for vsscale, which shifts chroma itself, takes float only, and joins the result with CPU planes, so a CPU clip gets a CPU clip back.
- **Three-stage compute graph** (`src/filters/artcnn/artcnn.comp`, `src/filters/artcnn/variants.cmake`):
  - `ENTRY_FIRST` (`1 -> F`) / `ENTRY_FIRST_CHROMA` (`3 -> F`, also for RGB): 3x3 zero-padded convolution into packed FP16 feature tensors. Uses `PIXEL_MAJOR` specialization constant (`0` for plain group-major `[y][group][x]`, `1` for cooperative pixel-major `[y][x][group]`).
  - `ENTRY_WINO` / `ENTRY_WINO_T2` / `ENTRY_WINO_T4` / `ENTRY_WINO_COOPMAT`: internal `F -> F` 3x3 Winograd `F(2x2, 3x3)` with fused bias, ReLU/SiLU, and optional skip add. Plain FP32 `ENTRY_WINO` stays as the automatic fallback when `feat_shader_float16` is absent.
  - `ENTRY_TAIL` (`F -> 4`, 2x2 DCR DepthToSpace + `[0, 1]` clip) / `ENTRY_TAIL_COOPMAT` (16x8x16 FP32-acc tensor-core tail) / `ENTRY_TAIL_CHROMA` (`F -> 1`, `2`, or `3` planes at 1x; 2 are U and V).
- **Outputs**: a chroma network's frame reuses the source's Y plane without a copy (`newVideoFrame2`), and only planes 1 and 2 are marked written. With `flexible_output_prop` each output plane is a gray GPU frame in the frame properties, which is what vsscale's chroma scalers ask for; `std.PropToClip` passes them on without leaving the GPU.
- **16-bit integer `_Range`**: `artcnn_u16_range` maps 16-bit samples to `[0, 1]` and back using `_Range` (`1` = full, `0` or absent = limited, matching `zimg` and the other vsfeel filters; RGB is full unless marked). Full-range chroma uses neutral `32768` (`uv_off = 0.5`).
- **Strip tiling & lazy shared scratch**: frames split vertically into strips whose per-layer start row `y0[l]` rounds down to an even row (`(out_y0 - rem) & ~1`) so 2x2 Winograd tile parity stays bit-identical to full-frame execution. Three (`C`) or four (`R`) scratch buffers are allocated lazily on the first rendered frame under `frame_lock`, serialized by compute storage barriers, and bounded to 2 concurrent in-flight frames. `R` networks and those with 64 or more channels submit one strip per command buffer (`strips_per_submit = 1`), and a network that costs more than twice `R8F64` per pixel gets shorter strips: `R16F96` has 256 rows at 1080p, about 0.25 s each on a busy Radeon 8060S. vs-mlrt's `overlap` and `tilesize` are only checked.
- **Secondary command buffers on NVIDIA** (`artcnn_ensure_wino_sec_cbs`): when `vsfeel_tuning().artcnn_sec_cb` is enabled (NVIDIA default `true`, AMD `false`), each strip's Winograd loop is recorded once into a `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT` secondary buffer after scratch allocation and executed via `vkCmdExecuteCommands` between dynamic `ENTRY_FIRST` and `ENTRY_TAIL`. `freeGPUExecPool` drains all submissions before destroying the secondary pool.
- **Tests**: `tests/test_artcnn.py` writes small random networks as ONNX files (`tests/artcnn_network.py`) and compares with the same network in numpy, which was checked once against ONNX Runtime. The released files run where vs-jetpack has downloaded them with `--global`.

## Performance

- **Avoiding the NVIDIA sustained-run slow phase**: repeated per-frame inline recording of the Winograd loop triggered a ~22x slow phase on NVIDIA after ~5–15 seconds (e.g. 0.23 ms -> 5.21 ms per dispatch in a paired standalone test). Executing the Winograd loop via a secondary command buffer avoids the slow phase completely — re-recording the secondary buffer each time avoided it as well; the driver's internal cause is unknown. It follows the driver, not the generation: recorded inline, `R8F64` at 1080p collapses within 30 s on an RTX 3060 (driver 620.73.04) and an RTX 4070 (615.71.09) and dips briefly on an RTX 5070 Ti (615.78.08), and stays steady on an RTX 3060, a 4090 (both 595.99.02), and a 2080 Ti (595.112.07). Verified 0 dips across 60s 1080p `GRAYS` screens (`requests=4`, `threads=4`) on both RTX 5070 Ti Laptop and RTX 5090 Desktop across `C4F16`, `C4F32`, and `R8F64`.
- **Group-major plain layout + shared input transform + prefetch**: plain Winograd stores `[y][group of 8][x]` so lanes fetch contiguous 16-byte groups. Prefetching the next 34x10 tile into registers before the current block's dot products and staging the transformed tile in the same 16 KiB shared array keeps barriers at `4 * (F / 8) - 1` and avoids bank conflicts via even/odd column splitting.
- **Vendor-specific Winograd tile shapes** (`src/core/vsfeel_devices.h`; all fps below are 20s 1080p `GRAYS` `requests=4`, `threads=4` screens):
  - **AMD RADV**: `ENTRY_WINO` (`T1`, 1 tile/lane, 64-lane Wave64) wins every model. 64-row strips on plain `C4F32` keep three 1920-wide scratch tensors under 28 MiB in cache (79.6 -> 110.2 fps on Radeon 8060S).
  - **NVIDIA `F=16`, `F=64`**: `ENTRY_WINO_T2` (2 tiles/lane, 32-lane warp) wins (`C4F16` 324.9 fps, `R8F64` 7.7 fps on 5070 Ti; 23.4 fps on 5090).
  - **NVIDIA `F=32`**: `ENTRY_WINO_T4` (4 tiles/lane, 128 threads, 128 tiles/WG, 32 KiB shared memory, incremental exact-rounding fold) halves the weight reads per tile, and only the 50 series gains from it: `C4F32` +19.2% on the 5070 Ti laptop (111.9 -> 133.4 fps) and +22.6% on the 5090 (338.2 -> 414.6). The others run `ENTRY_WINO_T2`. `Tuning::artcnn_wino_t4_f32` follows `meshAndTaskShaderDerivatives`, which only the 50 series reports. `C4F32` fps by tiles per thread, 1080p `GRAYS`, frames in video memory, 2026-12-26:

    | Card (driver) | 1 | 2 | 4 |
    |---|---|---|---|
    | RTX 2080 Ti (595.112.07) | 56 | **71** | 51 |
    | RTX 3060 (595.91.07) | 41 | **52** | 50 |
    | RTX 4070 (615.71.09) | 96 | **124** | 121 |
    | RTX 4090 (595.99.02) | 240 | **294** | 286 |
    | RTX 5070 (595.91.07) | 101 | 131 | **139** |

- **Driver 595 has two oddities**: `R8F64` runs at 2.3 fps on an RTX 3060 with 595.91.07, against 3.4 with 580.126.09 and 3.5 with 620.73.04, on other machines of the same card. And on the 5090 and 5070 it is 74 dB from ONNX Runtime with 595, 88 dB with every other driver and card tried. Neither has a workaround.
- **Explicit FP16 rounding**: `ENTRY_FIRST` (`F >= 32`) writes `f16vec4` directly so SPIR-V uses round-to-nearest-even, and `C4F32`/`R8F64` fold outer Winograd rows first, raising `R8F64` plain accuracy from 73.7–76.6 dB to 85.0–90.9 dB against CPU ORT FP32.
- **TensorRT, for the record** (11.5.0.63, TensorRT-RTX 1.8.2.18, vs-jetpack 3.0.0, 2026-12-26). The page compares with ncnn, which runs on every GPU. fps at 1080p, 32-bit float, 16 requests, ours with its frames in video memory and TensorRT with them in RAM; with half floats one stream is up to 32% faster on the 5090, up to 16% on the 5070 Ti, and within 5% elsewhere. ours / one stream (vs-jetpack's default) / two streams / TensorRT-RTX:

  | Card (driver) | `C4F16` | `C4F32` | `R8F64` |
  |---|---|---|---|
  | RTX 5090 (595.91.07) | 966 / 243 / 365 / 235 | 407 / 214 / 346 / 200 | 23.7 / 41.6 / 44.6 / 62.0 |
  | RTX 4090 (595.99.02) | 843 / 328 / 372 / 335 | 297 / 250 / 359 / 240 | 15.4 / 42.1 / 45.3 / 48.9 |
  | RTX 5070 Ti (615.78.08) | 512 / 268 / 285 / 268 | 236 / 205 / 253 / 194 | 13.7 / 22.6 / 23.5 / 33.4 |
  | RTX 5070 (595.91.07) | 348 / 247 / 313 / 227 | 143 / 179 / 275 / 162 | 8.2 / 15.8 / 16.3 / 23.1 |
  | RTX 4070 (615.71.09) | 305 / 228 / 394 / 221 | 122 / 159 / 185 / 141 | 7.7 / 16.5 / 16.7 / 20.7 |
  | RTX 3060 (580.126.09) | 162 / 110 / 200 / 103 | 61 / 75 / 109 / 70 | 3.4 / 8.6 / 8.8 / 9.4 |
  | RTX 2080 Ti (595.112.07) | 180 / 142 / 260 / --- | 49 / 104 / 168 / --- | 3.9 / 13.4 / 14.2 / --- |

  The laptop's RTX 5070 Ti (615.78.08, 140 W, RAM to RAM, 4 requests): 326 / 235 / 411 / 201, 134 / 157 / 221 / 137, 7.8 / 13.0 / 13.4 / 18.4, and our cooperative matrix path 428, 245, 19.3. TensorRT-RTX refuses Turing. `R8F64` is where TensorRT leads everywhere. It uses the tensor cores, and on the laptop our path that does so too is ahead of it.
- **Cooperative matrix path** (`VSFEEL_ARTCNN_COOPMAT=1`): uses `VK_KHR_cooperative_matrix` 16x16x16 FP16 Winograd and 16x8x16 FP32 tail. Stays opt-in because stock VapourSynth Vulkan does not yet enable the device extension.
- **Turing never takes the matrix path**, not even with the switch: `C4F32` and `R8F64` came out wrong on an RTX 2080 Ti. It's a bug in NVIDIA's compiler for that generation, confirmed by one of its engineers in ggml-org/llama.cpp#19075; llama.cpp turned its path off there, too (#19290).

## Historical

- **2026-12-25 — Initial luma filter and cooperative-matrix path.** Implemented `C4F16`, `C4F32`, `R8F64` with shrinking-halo strip tiling, lazy shared scratch, plain Winograd `T1`/`T2`, and `VK_KHR_cooperative_matrix` Winograd + tail.
- **2026-12-26 — Secondary command buffers, plain Winograd speedups, and all nine models.** Eliminated the NVIDIA sustained-run slow phase with secondary command buffers; added group-major layout, tile prefetch, 64-row RADV `C4F32` strips, and NVIDIA `T4` for `F=32` (+6% to +44% plain fps across all three GPUs); added all nine models with zero-copy Y chroma and 16-bit `_Range`; dropped FP32-acc cooperative-matrix variants and unused debug knobs.
- **2026-12-26 — `ArtCNN(model=)` became `Model(network_path)`.** The nine embedded networks (5.7 MB) went away for an ONNX reader, and the JPEG networks and `R16F96` came in.

## Open work

- Enable `VK_KHR_cooperative_matrix` by default once VapourSynth's Vulkan core requests the extension, enables `cooperativeMatrixFeatures`, and exposes enabled device extensions to plugins.
- `feel_aa` could use `Backend.VSFEEL` by default. Its frames would still go through RAM, because vsscale clamps the clip with `vszip.Limiter` before any backend sees it; calling `Model` directly there would avoid that and allow 16-bit input.
- Cooperative matrices for 96 channels: `ENTRY_WINO_COOPMAT` splits the channels over 1 or 2 subgroups, which 6 blocks of 16 don't fit.

## Do not retry

All fps comparisons below are 1080p `GRAYS` `requests=4`, `threads=4` screens.

- **`ENTRY_WINO_T4` for `F=64`**: 256 threads with 4 tiles/lane hit the 255-register ceiling on Blackwell (1 CTA/SM), slowing `R8F64` on 5070 Ti from 7.8 to 7.7 fps. Keep `T4` gated to `F=32` on NVIDIA only.
- **`T2M16` (16-channel-at-a-time Winograd loop)**: doubled shared memory and register pressure, regressing both `C4F32` (120.0 vs `T4` 133.6 fps) and `R8F64` (7.5 vs `T2` 7.8 fps) on 5070 Ti.
- **Delayed-zero prefetch clamping**: clamping out-of-bounds coordinates in `prefetch()` and masking to zero in `stage_block()` added address ALU and extra global loads, regressing Radeon 8060S (`C4F32` 110.2 -> 101.3 fps, `R8F64` 7.7 -> 7.3 fps) and 5070 Ti (`C4F32` `T4` 133.3 -> 119.5 fps).
- **Staging all Winograd weights in shared memory (RADV)**: raised `R8F64` shared allocation to 32 KiB and dropped 1080p Radeon 8060S throughput to 4.65 fps.
- **Winograd `F(4x4, 3x3)` FP32 prototype (RADV)**: needed 192 VGPRs, ran at 3.2 fps on `R8F64`, and broke strip invariance because 4-row tile parity depends on the lower halo.
- **Forcing `RADV_PROFILE_PSTATE=none` during RGP captures on RDNA 3.5**: triggers a GPU hang/reset (Mesa #5260); always leave Mesa's default profiling state intact.

## Debug env vars

- `VSFEEL_ARTCNN_COOPMAT`: `=1` turns the cooperative-matrix path on, `=0` off (the default; falls back to plain on Turing and if the device lacks the extension).
- `VSFEEL_ARTCNN_SEC_CB=0|1`: override pre-recorded Winograd secondary command buffers (default on NVIDIA, off on AMD).
- `VSFEEL_ARTCNN_STRIP_H=<rows>`: override strip height in input rows (`0` disables stripping).
- `VSFEEL_ARTCNN_TILES=1|2|4`: override plain FP16 Winograd tiles per lane (`4` applies to `F=32` only; default from device tuning).
