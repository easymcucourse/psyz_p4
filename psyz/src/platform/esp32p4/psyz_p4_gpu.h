/* SPDX-License-Identifier: MPL-2.0
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */
/*
 * ESP32-P4 GPU backend for PSY-Z.
 *
 * The `Draw_*` backend (draw.h) is implemented on top of p4-psx-hal, which
 * owns VRAM and the rasteriser.  These helpers keep the board-facing API of
 * the former in-tree backend.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bring up the HAL GPU (VRAM, SRAM hot-FB, 2D-DMA, Core 1 raster worker).
 * Called lazily by the HAL too; safe to call more than once. */
void Psyz_P4_GpuInit(void);

/* Rasterise pending primitives and write the SRAM hot-FB back to VRAM. */
void Psyz_P4_FlushHotFbToVram(void);

/* 1024x512 RGB5551 VRAM (flushed first).  Replaces the old g_RawVram array. */
uint16_t* Psyz_P4_Vram(void);

/* VRAM rectangle -> tightly packed RGB565 (PIE accelerated in the HAL). */
void Psyz_P4_ScanoutRgb565(uint16_t* dst_rgb565, int x, int y, int w, int h);

/* Current display window from GP1(05h/07h/08h). */
void Psyz_P4_GetDisplayWindow(int* x, int* y, int* w, int* h, int* enabled);

#ifdef __cplusplus
}
#endif
