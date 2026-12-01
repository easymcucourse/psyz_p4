/* SPDX-License-Identifier: MPL-2.0
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */
/*
 * ESP32-P4 GPU backend for PSY-Z: an adapter onto p4-psx-hal.
 *
 * PSY-Z's libgpu decodes the GP0 queue into the `Draw_*` backend calls of
 * draw.h.  This file turns each call back into the documented GP0/GP1 command
 * words and hands them to p4-psx-hal, which owns the rasteriser (dual-core
 * stripes, SRAM hot-FB, 2D-DMA texture cache, PIE SIMD).  SDK structures
 * (RECT, DISPENV, ...) stop here; the HAL only ever sees hardware words.
 */
#include "psyz_p4_gpu.h"

#include <psyz.h>
#include <libgpu.h>
#include <stdint.h>

#include "p4hal.h"

#include "../../draw.h"

static inline uint32_t xy(int x, int y) {
    return ((uint32_t)(y & 0xFFFF) << 16) | (uint32_t)(x & 0xFFFF);
}

/* ---- public ESP32-P4 helpers (psyz_p4_gpu.h) ---------------------------- */

void Psyz_P4_GpuInit(void) { (void)p4hal_gpu_vram(); }

void Psyz_P4_FlushHotFbToVram(void) { (void)p4hal_gpu_vram(); }

uint16_t* Psyz_P4_Vram(void) { return p4hal_gpu_vram(); }

void Psyz_P4_ScanoutRgb565(uint16_t* dst_rgb565, int x, int y, int w, int h) {
    p4hal_gpu_scanout_rgb565(dst_rgb565, x, y, w, h);
}

void Psyz_P4_GetDisplayWindow(int* x, int* y, int* w, int* h, int* enabled) {
    p4hal_display_window_t win;
    p4hal_gpu_display_window(&win);
    if (x) *x = win.x;
    if (y) *y = win.y;
    if (w) *w = win.w;
    if (h) *h = win.h;
    if (enabled) *enabled = win.enabled;
}

/* ---- display control (GP1) ---------------------------------------------- */

void Draw_Reset(void) { p4hal_gpu_gp1(0x00000000); }

void Draw_DisplayEnable(unsigned int on) {
    p4hal_gpu_gp1(0x03000000u | (on ? 0u : 1u));
}

void Draw_DisplayArea(unsigned int x, unsigned int y) {
    p4hal_gpu_gp1(0x05000000u | (x & 0x3FF) | ((y & 0x1FF) << 10));
}

void Draw_DisplayHorizontalRange(unsigned int start, unsigned int end) {
    p4hal_gpu_gp1(0x06000000u | (start & 0xFFF) | ((end & 0xFFF) << 12));
}

void Draw_DisplayVerticalRange(unsigned int start, unsigned int end) {
    p4hal_gpu_gp1(0x07000000u | (start & 0x3FF) | ((end & 0x3FF) << 10));
}

/* DisplayMode's bitfields are laid out exactly like GP1(08h) bits 0..7. */
void Draw_SetDisplayMode(DisplayMode* mode) {
    p4hal_gpu_gp1(0x08000000u | (*(const uint32_t*)mode & 0xFF));
}

void Draw_PutDispEnv(DISPENV* disp) {
    Draw_DisplayArea((unsigned)disp->disp.x, (unsigned)disp->disp.y);
}

/* ---- drawing environment (GP0 E1h..E6h) --------------------------------- */

/* ParamDrawTexpageMode mirrors GP0(E1h) bits 0..13; libgpu passes the raw word. */
void Draw_SetTexpageMode(ParamDrawTexpageMode* p) {
    p4hal_gpu_gp0(0xE1000000u | (*(const uint32_t*)p & 0x3FFF));
}

/* libgpu hands over mask*8-1 and offset*8 (pixels); re-encode the 5-bit fields. */
void Draw_SetTextureWindow(unsigned int mask_x, unsigned int mask_y,
                           unsigned int off_x, unsigned int off_y) {
    uint32_t mx = ((mask_x + 1) / 8) & 0x1F, my = ((mask_y + 1) / 8) & 0x1F;
    uint32_t ox = (off_x / 8) & 0x1F, oy = (off_y / 8) & 0x1F;
    p4hal_gpu_gp0(0xE2000000u | mx | (my << 5) | (ox << 10) | (oy << 15));
}

void Draw_SetAreaStart(int x, int y) {
    p4hal_gpu_gp0(0xE3000000u | ((uint32_t)x & 0x3FF) | (((uint32_t)y & 0x3FF) << 10));
}

void Draw_SetAreaEnd(int x, int y) {
    p4hal_gpu_gp0(0xE4000000u | ((uint32_t)x & 0x3FF) | (((uint32_t)y & 0x3FF) << 10));
}

void Draw_SetOffset(int x, int y) {
    p4hal_gpu_gp0(0xE5000000u | ((uint32_t)x & 0x7FF) | (((uint32_t)y & 0x7FF) << 11));
}

void Draw_SetMask(int bit0, int bit1) {
    p4hal_gpu_gp0(0xE6000000u | (bit0 ? 1u : 0u) | (bit1 ? 2u : 0u));
}

/* ---- VRAM transfers ----------------------------------------------------- */

void Draw_ClearImage(RECT* rect, u_char r, u_char g, u_char b) {
    uint32_t cmd[3] = {
        0x02000000u | r | ((uint32_t)g << 8) | ((uint32_t)b << 16),
        xy(rect->x, rect->y),
        xy(rect->w, rect->h),
    };
    p4hal_gpu_gp0_block(cmd, 3);
}

void Draw_LoadImage(RECT* rect, u_long* p) {
    if (!p || rect->w <= 0 || rect->h <= 0) return;
    uint32_t hdr[3] = {0xA0000000u, xy(rect->x, rect->y), xy(rect->w, rect->h)};
    size_t words = ((size_t)rect->w * (size_t)rect->h + 1) / 2;
    p4hal_gpu_gp0_block(hdr, 3);
    p4hal_gpu_gp0_block((const uint32_t*)p, words);
}

void Draw_StoreImage(RECT* rect, u_long* p) {
    if (!p || rect->w <= 0 || rect->h <= 0) return;
    uint32_t hdr[3] = {0xC0000000u, xy(rect->x, rect->y), xy(rect->w, rect->h)};
    size_t words = ((size_t)rect->w * (size_t)rect->h + 1) / 2;
    p4hal_gpu_gp0_block(hdr, 3);
    uint32_t* dst = (uint32_t*)p;
    for (size_t i = 0; i < words; i++) dst[i] = p4hal_gpu_read();
}

void Draw_MoveImage(RECT* rect, unsigned int x, unsigned int y) {
    uint32_t cmd[4] = {
        0x80000000u,
        xy(rect->x, rect->y),
        xy((int)x, (int)y),
        xy(rect->w, rect->h),
    };
    p4hal_gpu_gp0_block(cmd, 4);
}

/* ---- primitives & batching ---------------------------------------------- */

int Draw_PushPrim(u_long* packets, int max_len) {
    if (max_len <= 0) return 1;
    const uint32_t* w = (const uint32_t*)packets;
    size_t n = p4hal_gpu_gp0_packet_words(w, (size_t)max_len);
    p4hal_gpu_gp0_block(w, n);
    return (int)n;
}

void Draw_ResetBuffer(void) {}
void Draw_FlushBuffer(void) { p4hal_gpu_flush(); }
int Draw_ExequeSync(void) { return 0; }
