# PSY-Z (ESP32-P4 Port)

> **ESP32-P4 Port**: This repository (`psyz_p4`) is a port of the **PSY-Z SDK** (and matching PSY-Q decompilation) adapted for **ESP32-P4 (RISC-V / ESP-IDF)**, enabling PlayStation 1 games and homebrew built against PSY-Q APIs to run natively on ESP32-P4 hardware (e.g. [esp_mgs](https://github.com/easymcucourse/esp_mgs)).

PSY-Z SDK is a drop-in replacement for the PlayStation 1 Runtime Library called PSY-Q, allowing games designed for the PlayStation 1 to be compiled and run natively on modern platforms and embedded targets such as ESP32-P4.

PSY-Z is not an emulator or a static recompiler. It is a porting library written in C that replaces as many API calls as possible with counterparts on other platforms. Currently, it targets multiple platforms, supporting both 32-bit and 64-bit architectures out of the box. The same applications and games will work on all platforms, including the PlayStation 1, with minimal changes.

PSY-Z adheres to the PSY-Q library contracts, focusing on compatibility rather than accuracy. It does not aim to produce 1:1 output compared to real hardware and does not reproduce game bugs that rely on misuse of the PlayStation 1 hardware. The goal is to help port games and run them as native applications.

## Supported platforms

The platforms currently supported include:

- **ESP32-P4** (RISC-V, ESP-IDF) — *this port*
- **Linux** (x86_64)
- **macOS** (ARM64)
- **Windows** (x86, x64, ARM64) with support for MSVC, Clang, and MinGW

Support for other platforms such as **Android** or **6th generation consoles** is planned once compatibility with the existing platforms is further extended.

PSY-Z is designed to be extensible, and support for additional platforms may be added in the future.

## ESP32-P4 Port & Optimizations

`psyz_p4` ships as a ready-to-use **ESP-IDF component** (`CMakeLists.txt`, `Kconfig`, `linker.lf`) with a dedicated ESP32-P4 hardware-accelerated platform backend under `psyz/src/platform/esp32p4/`. It is engineered to exploit every ESP32-P4 subsystem — **Dual-Core 400 MHz RV32IMAFC + RV32F FPU + 128-bit PIE SIMD (`xesppie`) + Hardware Zero-Overhead Loops (`xesploop`) + 2D-DMA M2M + Internal HP SRAM** — while keeping full PSY-Q API compatibility and bit-exact CRC verification.

> **Hardware layer split out.** The ESP32-P4 rasteriser, 2D-DMA engine, PIE
> kernels and SPU mixer now live in the MPL-2.0
> [`p4-psx-hal`](../p4-psx-hal) component, which contains no PSY-Q headers or
> decompiled code. `psyz/src/platform/esp32p4/` here is a thin adapter:
> `psyz_p4_gpu.c` re-encodes `Draw_*` calls as GP0/GP1 words and
> `psyz_p4_spu.c` forwards the register-level `Psyz_Spu*` interface. Items 4–7
> below describe that HAL code; its options are `CONFIG_P4HAL_*`.

### Optimization Summary by Subsystem

#### 1. GTE Geometry & Math (`psyz/src/psyz/libgte.c`, `libgte_hw_sqrt.c`)
- **Hardware RV32F Square Root (`CONFIG_PSYZ_GTE_HW_SQRT`)**: Uses native `fsqrt.s` (`sqrtf`) with exact integer refinement for `SquareRoot0` / `SquareRoot12` and `VectorNormal` (**8.94×** speedup: `2.647 → 0.296 µs/vec`).
- **RV32F 32-bit FPU Fast Path (`CONFIG_PSYZ_GTE_FAST_FPU`)**: Replaces 64-bit software `long long` arithmetic in `RTPS`/`RTPT` and `ApplyMatrix` with single-precision FPU ops while preserving PSX UNR projection division saturation (`sz <= h/2` → `0x1FFFF`), 16.16 `OFX`/`OFY` floor rounding, and `[-1024, 1023]` clamping (**2.07×–4.53×** speedup, max error ≤ 1 px).
- **Correctness & Memory Placement**: Fixes negative `SX` sign-extension in `RotTransPers*`/`RotAverage*` via `pack_xy()` and pins hot GTE register state in zero-wait internal DRAM (`DRAM_ATTR`).

#### 2. GPU Command Queue & Async Frame Pipeline (`psyz/src/psyz/libgpu.c`)
- **Zero-Overhead Release Queue (`CONFIG_PSYZ_GPU_DEBUG_PROBES=n`)**: Strips verbose `ESP_PLATFORM` `[env]`/`[prim]`/`[cover]` diagnostic probes out of `Psyz_GpuExeque()` by default, saving **~691 µs/frame**.
- **Async GPU Kick & Non-Blocking `DrawSync(1)`**: Adds `Psyz_GpuKickAsync()` with weak backend hooks (`Draw_FlushBufferAsync()` / `Draw_IsAsyncBusy()`) and non-blocking `psyz_sync(1)`, enabling frame-level overlap between Core 0 game/GTE logic and Core 1 rasterization.
- **Fast Enqueue & Safe Pointer Validation**: Inlines small 32-bit packet word copies inside `GPU_Enqueue()`, implements reversed ordering-table initialization (`ClearOTagR`), and validates OT/primitive chain pointers against ESP32-P4 memory windows (PSRAM `0x48000000–0x4A000000`, HP SRAM `0x4FF00000–0x4FFC0000`, LP RAM `0x50100000–0x50110000`).

#### 3. Portable Software Rasterizer (`psyz/src/platform/soft_raster.inc.c`)
- **Single-Reciprocal Triangle Setup**: Replaces 15× 64-bit divisions (`__divdi3`) per triangle with a single `inv32` reciprocal and integer multiplies.
- **RV32-Friendly Inner Loops**: Removes register-pressure-inducing 2× unrolling on RV32, adds a branchless `sat5[64]` texture modulation table, and separates 16-way 4bpp and 4-way 8bpp CLUT caches.

#### 4. ESP32-P4 128-bit PIE SIMD & Hardware Loop Kernels (p4-psx-hal `gpu/p4hal_pie.S`)
Hand-written RV32 `xesppie` + `esp.lp.setup` assembly kernels processing 8× 16-bit elements (128 bits) per cycle-optimized iteration (`CONFIG_PSYZ_P4_PIE_SIMD`):
- **Opaque Fill (`psyz_pie_fill_u16_aligned`)**: Up to **9.67×** speedup on HP SRAM (`978.4 → 101.2 µs` for `320×240`).
- **4-Mode Semi-Transparent Flat Blend (`psyz_pie_blend_flat_aligned`)**: Supports all four PSX `abr = 0..3` equations (`(B+F)/2`, `sat(B+F)`, `sat(B-F)`, `sat(B+F/4)`) with **5.97×–9.68×** speedup and 100% bit-exact CRC match.
- **Long Opaque Gouraud Spans (`psyz_pie_gouraud_span_aligned`)**: Accelerates untextured Gouraud spans (`n >= 32`) by **4.71×**.
- **Display Color Conversion (`psyz_pie_bgr555_to_rgb565_aligned` / `Psyz_P4_ScanoutRgb565`)**: Converts PSX `BGR5551` → display `RGB565` at **1.63×** from PSRAM (`1.63 ms`) and **3.91×** from HP SRAM (`0.68 ms`), 100% CRC match.
- **SPU Stereo Mixing (`psyz_pie_add_s16_sat_aligned`)**: Saturating 16-bit vector addition (`esp.vadd.s16`) for 24-voice mixing (**11.64×** speedup: `379.4 → 32.6 µs/block`).

#### 5. Dual-Core Dynamic Work-Stealing Rasterization (p4-psx-hal `gpu/p4hal_gpu.c`)
- **Dynamic Fine-Grained Stripes (`CONFIG_PSYZ_P4_DUAL_CORE_RASTER`)**: Splits the active draw area into 8–16 row horizontal stripes (default `12`) claimed lock-free via `atomic_fetch_add` across Core 0 and a Core 1 worker task.
- **Audio-Safe Scheduling**: Runs the Core 1 raster worker at a priority strictly below the real-time SPU/I2S audio task (`CONFIG_PSYZ_P4_RASTER_WORKER_PRIO`), preventing static 50/50 split stalls when Core 1 services 24-voice audio (**1.86×–1.96×** uncontended; **1.34×+** with 0 audio overruns under 24-voice load).
- **Bit-Exact Stripe Stepping**: Initializes triangle edge/attribute iterators from `miny_full` and steps by `dy_skip` rows so dual-core output matches single-core output bit-for-bit (100% CRC match).

#### 6. Internal HP SRAM Hot-Framebuffer & 2D-DMA Engine (p4-psx-hal `gpu/p4hal_dma2d.c`)
- **128-Byte Cache-Aligned VRAM**: Aligns the 1 MiB PSX VRAM (`g_RawVram`) in Hex PSRAM to ESP32-P4's 128-byte L2 cache line boundary for zero-fault `esp_cache_msync()` DMA transfers.
- **150 KiB HP SRAM Hot-Framebuffer (`CONFIG_PSYZ_P4_SRAM_HOT_FB`)**: Renders the active `320×240` draw buffer in zero-wait internal HP SRAM and flushes back to PSRAM VRAM via 2D-DMA in **0.305 ms** (504 MB/s, **4.38×** vs CPU), lifting combined dual-core textured rasterization to **2.12×** over single-core PSRAM.
- **2D-DMA 4bpp Texture Band Cache (`CONFIG_PSYZ_P4_DMA2D_TCACHE`)**: Prefetches and pins active 64-row 4bpp texture bands into internal HP SRAM (packed 8 KiB, or optional pre-unpacked 8bpp 16 KiB via `CONFIG_PSYZ_P4_TCACHE_UNPACK_8BPP` for single-`lbu` sampling, +9–19% inner-loop speed) with lock-free dual-core pin/unpin and automatic internal-SRAM reserve protection.
- **Hardware 2D-DMA VRAM Block Ops (`CONFIG_PSYZ_P4_DMA2D_VRAM_OPS`)**: Offloads `LoadImage` (**1.71×**, 174 MB/s) and non-overlapping `MoveImage` (**2.37×**, 174 MB/s) rectangles ≥ 1024 px to 2D-DMA M2M with automatic CPU fallback on overlap.

#### 7. SPU Audio Engine (desktop: `psyz/src/psyz/psyz_spu.c`; ESP32-P4: p4-psx-hal `spu/p4hal_spu.c`)
- **Split SRAM / PSRAM Layout**: Keeps hot 24-voice state (`spu_voices`) in internal DRAM while storing the 512 KiB SPU RAM and CD audio ring in PSRAM (`EXT_RAM_BSS_ATTR`).
- **Low-Overhead Synthesis**: Replaces ADSR `%` modulo with power-of-2 bitmask `&`, reads non-wrapping ADPCM blocks directly without `memcpy`, and batches voice mixing per block using PIE 128-bit SIMD (`CONFIG_PSYZ_P4_SPU_PIE_MIX`).

---

### ESP32-P4 Hardware Benchmarks

Measured on **ESP32-P4 @ 400 MHz** (200 MHz Hex PSRAM, ESP-IDF v5.5, `-O2` perf build):

| Module | Benchmark | Baseline | Optimized | Speedup | Verification |
| --- | --- | ---: | ---: | ---: | --- |
| GTE | `VectorNormal` (`sw_sqrt` → RV32F `fsqrt.s`) | 2.647 µs/vec | **0.296 µs/vec** | **8.94×** | Exact int refine |
| GTE | `RotTransPers` (64-bit C → RV32F `float`) | 0.875 µs/v | **0.193 µs/v** | **4.53×** | UNR sat + clamp |
| GPU Queue | `Psyz_GpuExeque` (disable debug probes) | — | **-691 µs/frame** | — | Identical |
| GPU Fill | `320×240` opaque fill (PSRAM C → SRAM PIE) | 978.4 µs | **101.2 µs** | **9.67×** | CRC MATCH |
| GPU Blend | `320×240` `abr=0..3` (SRAM C → SRAM PIE) | 5202–6489 µs | **657–872 µs** | **5.97–9.68×** | All 4 CRC MATCH |
| GPU Gouraud | `320×240` opaque Gouraud span (C → PIE) | — | — | **4.71×** | CRC MATCH |
| GPU Dual-Core + Hot-FB | `GT4 4bpp ×600` (1-core PSRAM → 2-core SRAM + 2D-DMA) | 123.28 ms | **58.51 ms** | **2.12×** | CRC MATCH |
| GPU 2D-DMA | SRAM Hot-FB `320×240` → PSRAM writeback | 1.335 ms | **0.305 ms** | **4.38×** | CRC MATCH (504 MB/s) |
| GPU 2D-DMA | `LoadImage 256×256` (CPU → 2D-DMA) | 1286.1 µs | **751.4 µs** | **1.71×** | CRC MATCH (174 MB/s) |
| GPU 2D-DMA | `MoveImage 320×240` (CPU → 2D-DMA) | 2086.0 µs | **881.8 µs** | **2.37×** | CRC MATCH (174 MB/s) |
| Display Scanout | `BGR5551 → RGB565 320×240` (SWAR → PIE PSRAM / SRAM) | 2658.1 µs | **1626 / 680.5 µs** | **1.63× / 3.91×** | CRC MATCH |
| SPU Audio | 24-voice × 256-frame stereo mix (C → PIE SIMD) | 379.4 µs | **32.6 µs** | **11.64×** | CRC MATCH |

**Real-World Application Result**: Used as the core PSX runtime in [esp_mgs](https://github.com/easymcucourse/esp_mgs) (*Metal Gear Solid* on WT9932P4-TINY), achieving a locked native **30.0 fps** (0 dropped frames over 600+ consecutive frames, >6 ms/frame idle headroom, 30.0 fps PPA display output, and full-rate 98.4 Hz SPU audio).

---

### ESP-IDF Integration & Kconfig Options

Add `psyz_p4` as a component (via `components/psyz_p4` or `EXTRA_COMPONENT_DIRS`) in your ESP-IDF project targeting `esp32p4`, add [`p4-psx-hal`](../p4-psx-hal) the same way, configure options under `menuconfig -> PSY-Z SDK (ESP32-P4 Port)` and `menuconfig -> p4-psx-hal`, and call `Psyz_P4_GpuInit()` / `Psyz_P4_ScanoutRgb565()` from your display task.

| Kconfig Option | Default (ESP32-P4) | Description |
| --- | :---: | --- |
| `CONFIG_PSYZ_GTE_HW_SQRT` | `y` | RV32F `fsqrt.s` for `SquareRoot0/12` & `VectorNormal` |
| `CONFIG_PSYZ_GTE_FAST_FPU` | `y` | RV32F 32-bit FPU fast path for `RTPS`/`RTPT`/`ApplyMatrix` |
| `CONFIG_PSYZ_GPU_DEBUG_PROBES` | `n` | Verbose GPU queue telemetry (keep `n` for release builds) |
| `CONFIG_PSYZ_P4_USE_GPU_BACKEND` | `y` | ESP32-P4 `Draw_*` adapter onto p4-psx-hal; set `n` if app supplies its own |

Rasteriser, 2D-DMA, PIE and SPU options moved to p4-psx-hal (`menuconfig -> p4-psx-hal`): `CONFIG_P4HAL_PIE_SIMD`, `CONFIG_P4HAL_DUAL_CORE_RASTER`, `CONFIG_P4HAL_STRIPE_ROWS`, `CONFIG_P4HAL_RASTER_WORKER_PRIO`, `CONFIG_P4HAL_SRAM_HOT_FB`, `CONFIG_P4HAL_DMA2D_TCACHE`, `CONFIG_P4HAL_TCACHE_SLOTS`, `CONFIG_P4HAL_TCACHE_UNPACK_8BPP`, `CONFIG_P4HAL_DMA2D_VRAM_OPS`, `CONFIG_P4HAL_SPU_PIE_MIX`, `CONFIG_P4HAL_FAST_MOD5_LUT`. Add p4-psx-hal to `EXTRA_COMPONENT_DIRS` next to `psyz_p4`. The old `g_RawVram` array is replaced by `Psyz_P4_Vram()`.

Recommended `sdkconfig.defaults` settings for ESP32-P4 (setting L2 Cache to 128 KiB frees an extra 128 KiB of internal HP SRAM for the Hot-Framebuffer, 2D-DMA texture cache, and internal task stacks):

```ini
CONFIG_SPIRAM=y
CONFIG_SPIRAM_SPEED_200M=y
CONFIG_SPIRAM_ALLOW_BSS_SEG_EXTERNAL_MEMORY=y
CONFIG_CACHE_L2_CACHE_128KB=y
CONFIG_COMPILER_OPTIMIZATION_PERF=y
```

## PSY-Q decomp

To achieve a high level of API compatibility and accuracy, PSY-Z utilizes decompiled PSY-Q code that matches the original binaries exactly. This decompilation is an ongoing process. Please navigate to the `decomp/` directory for more details.

This decomp is a spin-off of [sotn-decomp psxsdk](https://github.com/Xeeynamo/sotn-decomp/tree/master/src/main/psxsdk) and reuses from the [PSY-Q decomp by Sozud](https://github.com/sozud/psy-q-decomp).

## Integrate PSY-Z SDK

Porting a PlayStation 1 game or application to PSY-Z requires careful code modifications and build system integration to ensure compatibility across both the original PlayStation 1 hardware and modern platforms.

For a comprehensive guide, please refer to the **[Porting Guide](PORTING_GUIDE.md)**.

You can also look into the `samples/` directory for complete examples on how to set up a project to target both PlayStation 1 hardware and PSY-Z on PC.

## Set-up the PSY-Z SDK

At the root of the directory run `make -j`. This will download PSY-Q SDK 4.7 and populate `nugget/psyq` with the transformed `include` and `lib` folders. PCSX Redux will also be downloaded to compile the tool `psyq-obj-parser`, necessary to generate the libraries. This might take a while.

`nugget` is an important step to ensure you can cross-compile your source code to use both PSY-Z and PSY-Q. If you are not interested on cross-compiling your homebrew to both PlayStation 1 and PC, you can skip this step.

## Samples

Most of these examples are adaptations of the original PSY-Q SDK samples, designed to target both PS1 and all PSY-Z platforms. This is achieved via [nugget](https://github.com//pcsx-redux/nugget).

These samples are frequently used to test the quality of PSY-Z, assesting the feature set and to catch regressions.

## Architecture

The SDK is structured into three major folders:

### src/psyz

Contains the core of the SDK. The majority of the SDK calls are reimplemented here. Whenever an API call is platform-specific, the call is redirected to an equivalent function with the `My` prefix (e.g., `LoadImage` internally calls `MyLoadImage`). All platform-specific code is located in `src/platform`.

### src/platform

Platform-specific logic is found here. Each platform uses a subset of the source files in this folder. The build script instructs the linker to decide what platform-specific code needs to be used in the final executable. This means no `#ifdef` spam or function pointers. Everything is statically linked whenever possible.

### decomp/src

All the code in this folder mirrors the original PSY-Q libraries and it is powered by the matching decompilation of PSY-Q. Currently it targets PSY-Q 4.0.

## Why develop PSY-Z?

Before starting this project, I tried using both [libValkyrie](https://github.com/Gh0stBlade/libValkyrie) and [PsyCross](https://github.com/OpenDriver2/PsyCross/). However, each presented its own challenges, such as lack of 64-bit support, insufficient documentation, missing samples, or inflexibility when porting to new platforms. PSY-Z aims to solve these issues and more.

I also became increasingly fascinated by the PlayStation 1 hardware due to its simplicity and versatility. This project is a personal opportunity to learn more.

## Contributing

Contributions are welcome! If you find issues or want to add new features, please open an issue or submit a pull request. Ensure that any code you submit adheres to the project's coding standards and includes appropriate documentation.

## Special Thanks

Special thanks to [SoapyMan](https://github.com/SoapyMan) for the inspiration from their [PsyCross](https://github.com/OpenDriver2/PsyCross/) project.

Thanks to [grumpycoders/pcsx-redux](https://github.com/grumpycoders/pcsx-redux/) for their ongoing support to the PS1 development community and help.
