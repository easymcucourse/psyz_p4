/*
 * ESP32-P4 Hardware-Accelerated Software GPU Backend for PSY-Z.
 *
 * Implements the full PsyZ Draw_* backend interface (`draw.h`) on ESP32-P4:
 *   - 128-byte aligned 1 MiB PSX RGB5551 VRAM (`g_RawVram`) in Hex PSRAM
 *   - Optional 150 KiB Internal HP SRAM Hot-Framebuffer with 2D-DMA writeback
 *   - Dual-Core dynamic work-stealing stripe rasterization (8..16 row stripes,
 *     Core 1 worker stays below SPU audio priority for 0 audio overruns)
 *   - 2D-DMA 4bpp texture band cache (packed 8 KiB or unpacked 8bpp 16 KiB)
 *   - PIE 128-bit SIMD fill, 4-mode semi-transparent blend, long Gouraud spans,
 *     and BGR5551 -> RGB565 display scanout conversion
 *   - 2D-DMA accelerated LoadImage / MoveImage
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 MiB PSX VRAM in PSRAM (1024 x 512 RGB5551 halfwords, 128-byte aligned) */
extern uint16_t g_RawVram[512 * 1024];

/* Initialize the ESP32-P4 GPU backend (VRAM, SRAM hot-FB, 2D-DMA, worker).
 * Automatically called lazily on first draw if not invoked explicitly. */
void Psyz_P4_GpuInit(void);

/* Ensure the SRAM hot-framebuffer (if active and dirty) is written back to
 * PSRAM `g_RawVram` via 2D-DMA. */
void Psyz_P4_FlushHotFbToVram(void);

/* Fast PIE-accelerated PSX BGR5551 -> Display RGB565 scanout conversion.
 * Reads directly from internal HP SRAM Hot-FB when (x, y, w, h) hits it
 * (~0.68 ms for 320x240), otherwise reads from PSRAM `g_RawVram` (~1.63 ms).
 * `dst_rgb565` receives tightly packed `w * h` RGB565 pixels (prefer 16-byte
 * aligned destination and multiple-of-8 width for full PIE throughput). */
void Psyz_P4_ScanoutRgb565(uint16_t* dst_rgb565, int x, int y, int w, int h);

/* Query current PSX display window set via PutDispEnv / Draw_DisplayArea. */
void Psyz_P4_GetDisplayWindow(int* x, int* y, int* w, int* h, int* enabled);

#ifdef __cplusplus
}
#endif
