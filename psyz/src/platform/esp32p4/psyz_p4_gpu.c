/*
 * ESP32-P4 Hardware-Accelerated Software GPU Backend for PSY-Z.
 *
 * Implements every verified optimization from PSYZ_P4_OPTIMIZATION.md:
 *  - 128-byte aligned 1 MiB PSX VRAM in PSRAM + optional 150 KiB internal HP
 *    SRAM Hot-Framebuffer with 0.30 ms 2D-DMA writeback & direct PIE scanout.
 *  - Dual-Core dynamic work-stealing stripe rasterization (8..16 row stripes
 *    via atomic_fetch_add) so Core 1 stays preemptible by 24-voice SPU with
 *    zero audio overruns and 1.34x..1.96x scaling.
 *  - Bit-exact stripe attribute stepping from full clipped `miny_full`.
 *  - Clean 1 px/iter inner loops (no 2x manual unrolling register spill on
 *    RV32), per-core private pre-unpacked CLUT caches, branchless `sat5[64]`
 *    (or optional `mod5_lut[32][32]`), and 2D-DMA 4bpp/8bpp texture bands.
 *  - PIE 128-bit SIMD for opaque fills, all 4 semi-transparent abr blends,
 *    long Gouraud spans (n >= 32), and BGR5551 -> RGB565 scanout conversion.
 *  - 2D-DMA accelerated LoadImage / MoveImage.
 */
#include "psyz_p4_gpu.h"
#include "psyz_p4_dma2d.h"
#include "psyz_p4_pie.h"

#include <psyz.h>
#include <libgpu.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_attr.h"
#include "esp_heap_caps.h"
#include "esp_log.h"

#include "../../draw.h"
#include "../../internal.h"

static const char* TAG = "psyz_p4_gpu";

/* ---- Kconfig defaults -------------------------------------------------- */

#ifndef CONFIG_PSYZ_P4_PIE_SIMD
#define PSYZ_USE_PIE 1
#else
#define PSYZ_USE_PIE CONFIG_PSYZ_P4_PIE_SIMD
#endif

#ifndef CONFIG_PSYZ_P4_DUAL_CORE_RASTER
#define PSYZ_USE_DUAL_CORE 1
#else
#define PSYZ_USE_DUAL_CORE CONFIG_PSYZ_P4_DUAL_CORE_RASTER
#endif

#ifdef CONFIG_PSYZ_P4_STRIPE_ROWS
#define PSYZ_STRIPE_ROWS CONFIG_PSYZ_P4_STRIPE_ROWS
#else
#define PSYZ_STRIPE_ROWS 12
#endif

#ifdef CONFIG_PSYZ_P4_RASTER_WORKER_PRIO
#define PSYZ_WORKER_PRIO CONFIG_PSYZ_P4_RASTER_WORKER_PRIO
#else
#define PSYZ_WORKER_PRIO 5
#endif

#ifndef CONFIG_PSYZ_P4_SRAM_HOT_FB
#define PSYZ_USE_HOT_FB 1
#else
#define PSYZ_USE_HOT_FB CONFIG_PSYZ_P4_SRAM_HOT_FB
#endif

#ifdef CONFIG_PSYZ_P4_FAST_MOD5_LUT
#define PSYZ_USE_MOD5_LUT 1
#else
#define PSYZ_USE_MOD5_LUT 0
#endif

#define HOT_FB_MAX_W 320
#define HOT_FB_MAX_H 240
#define HOT_FB_BYTES (HOT_FB_MAX_W * HOT_FB_MAX_H * sizeof(uint16_t)) /* 150 KiB */

#define SEMITRANSP   0x02
#define TEXTURED     0x04
#define EXTRA_VERTEX 0x08
#define GOURAUD      0x10
#define TRIANGLE     0x20

/* 1 MiB PSX VRAM in PSRAM, 128-byte aligned for L2 cache & 2D-DMA */
EXT_RAM_BSS_ATTR __attribute__((aligned(128))) uint16_t g_RawVram[VRAM_H * VRAM_W];

static uint16_t* s_vram = g_RawVram;
static unsigned short cur_tpage = 0;
static bool s_gpu_inited = false;

static inline short s11(short v) {
    return (short)(((v & 0x7FF) ^ 1024) - 1024);
}

typedef struct {
    int x0, y0, x1, y1; /* draw area, inclusive */
    int ox, oy;         /* draw offset */
} SoftState;

static SoftState st = {0, 0, VRAM_W - 1, VRAM_H - 1, 0, 0};

typedef struct {
    int x, y;
} SoftPos;
static SoftPos display_area_px = {0, 0};
static SoftPos display_size_px = {320, 240};
static int display_enabled = 1;

/* ---- Internal HP SRAM Hot-Framebuffer state ---------------------------- */

static uint16_t* s_hot_fb = NULL;
static int s_hot_x0 = 0;
static int s_hot_y0 = 0;
static int s_hot_w = 0;
static int s_hot_h = 0;
static bool s_hot_valid = false;
static bool s_hot_dirty = false;

/* Active render target pointers for the current Draw_FlushBuffer batch */
static uint16_t* s_rt_base = NULL;
static int s_rt_x0 = 0;
static int s_rt_y0 = 0;
static int s_rt_stride = VRAM_W;

/* ---- Branchless saturation & optional 5-bit modulation LUT ------------- */

DRAM_ATTR static const uint8_t sat5[64] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31,
    31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31,
};

#if PSYZ_USE_MOD5_LUT
/* Optional 1 KiB 5-bit modulation LUT: mod5_lut[tex5][col5] */
DRAM_ATTR static uint8_t s_mod5_lut[32][32];
static bool s_mod5_lut_ready = false;

static void init_mod5_lut(void) {
    if (s_mod5_lut_ready) return;
    for (int t = 0; t < 32; t++) {
        for (int c = 0; c < 32; c++) {
            int v = (t * (c << 3)) >> 7;
            s_mod5_lut[t][c] = (uint8_t)(v > 31 ? 31 : v);
        }
    }
    s_mod5_lut_ready = true;
}
#endif

/* ---- Per-core private internal DRAM CLUT caches (zero locks) ----------- */

#define CLUT4_WAYS 16
#define CLUT8_WAYS 4

typedef struct {
    uint16_t raw[16];
    uint8_t r[16];
    uint8_t g[16];
    uint8_t b[16];
    uint16_t stp[16];
} UnpackedClut4;

DRAM_ATTR static UnpackedClut4 s_clut4[2][CLUT4_WAYS];
DRAM_ATTR static uint16_t s_clut4_key[2][CLUT4_WAYS];
DRAM_ATTR static uint8_t s_clut4_next[2];

DRAM_ATTR static uint16_t s_clut8[2][CLUT8_WAYS][256];
DRAM_ATTR static uint16_t s_clut8_key[2][CLUT8_WAYS];
DRAM_ATTR static uint8_t s_clut8_next[2];

static void clut_cache_flush_all(void) {
    for (int c = 0; c < 2; c++) {
        for (int i = 0; i < CLUT4_WAYS; i++) s_clut4_key[c][i] = 0xFFFF;
        for (int i = 0; i < CLUT8_WAYS; i++) s_clut8_key[c][i] = 0xFFFF;
        s_clut4_next[c] = 0;
        s_clut8_next[c] = 0;
    }
}

static inline const UnpackedClut4* IRAM_ATTR
clut4_get(int cid, uint16_t id, const uint16_t* src) {
    uint16_t* keys = s_clut4_key[cid];
    for (int i = 0; i < CLUT4_WAYS; i++) {
        if (keys[i] == id) {
            return &s_clut4[cid][i];
        }
    }
    int slot = s_clut4_next[cid]++ & (CLUT4_WAYS - 1);
    UnpackedClut4* dst = &s_clut4[cid][slot];
    for (int i = 0; i < 16; i++) {
        uint16_t tx = src[i];
        dst->raw[i] = tx;
        dst->r[i] = (uint8_t)(tx & 0x1F);
        dst->g[i] = (uint8_t)((tx >> 5) & 0x1F);
        dst->b[i] = (uint8_t)((tx >> 10) & 0x1F);
        dst->stp[i] = (uint16_t)(tx & 0x8000);
    }
    keys[slot] = id;
    return dst;
}

static inline const uint16_t* IRAM_ATTR
clut8_get(int cid, uint16_t id, const uint16_t* src) {
    uint16_t* keys = s_clut8_key[cid];
    for (int i = 0; i < CLUT8_WAYS; i++) {
        if (keys[i] == id) {
            return s_clut8[cid][i];
        }
    }
    int slot = s_clut8_next[cid]++ & (CLUT8_WAYS - 1);
    memcpy(s_clut8[cid][slot], src, 256 * sizeof(uint16_t));
    keys[slot] = id;
    return s_clut8[cid][slot];
}

/* ---- Command batching & dynamic work-stealing stripe state ------------- */

#define MAX_RENDER_CMDS  2048
#define MAX_RAST_STRIPES 64

enum { RCMD_TRI = 0, RCMD_SPRITE, RCMD_TILE, RCMD_LINE };

#define RFLAG_TEXTURED    0x01
#define RFLAG_SEMI        0x02
#define RFLAG_GOURAUD     0x04
#define RFLAG_UNPACKED_8B 0x08 /* cmd->page points to 256x64 u8 unpacked band */
#define RFLAG_NEUTRAL_COL 0x10 /* flat r==g==b==0x80 */

typedef struct {
    int16_t x, y;
    uint8_t u, v;
    uint8_t r, g, b;
    uint8_t _pad;
} SV16;

typedef struct {
    SV16 v[3];
    int16_t miny, maxy; /* Clipped screen Y span [miny..maxy] inclusive */
    uint32_t inv32;     /* Precomputed round(2^32/area) when 1<area<0x100000 */
    const void* page;   /* Pinned HP SRAM band or PSRAM VRAM page */
    const uint16_t* clut_src;
    uint16_t clut_id;
    uint8_t type;
    uint8_t flags;
    uint8_t bpp_abr;    /* low2=bpp, bits[3:2]=abr */
    uint8_t band_sh;    /* low4=stride_shift (6/8/10), bits[7:4]=v_base>>6 */
} RenderCmd;

EXT_RAM_BSS_ATTR static RenderCmd s_cmds[MAX_RENDER_CMDS];
static int s_cmd_count = 0;
static int s_clip_x0, s_clip_y0, s_clip_x1, s_clip_y1;

typedef struct {
    int16_t sy0, sy1;
} StripeBand;

DRAM_ATTR static StripeBand s_stripes[MAX_RAST_STRIPES];
DRAM_ATTR static int s_num_stripes;
DRAM_ATTR static volatile int s_next_stripe;
DRAM_ATTR static volatile int s_worker_done;
static TaskHandle_t s_worker_task = NULL;

static void flush_render_batch(void);

/* ---- Pixel helpers ----------------------------------------------------- */

static inline uint16_t blend5551(uint16_t back, int fr5, int fg5, int fb5,
                                 int abr) {
    int br = back & 0x1F;
    int bg = (back >> 5) & 0x1F;
    int bb = (back >> 10) & 0x1F;
    int r, g, b;
    switch (abr) {
    case 0:
        r = (br + fr5) >> 1;
        g = (bg + fg5) >> 1;
        b = (bb + fb5) >> 1;
        break;
    case 1:
        r = br + fr5;
        g = bg + fg5;
        b = bb + fb5;
        break;
    case 2:
        r = br - fr5;
        g = bg - fg5;
        b = bb - fb5;
        break;
    default:
        r = br + (fr5 >> 2);
        g = bg + (fg5 >> 2);
        b = bb + (fb5 >> 2);
        break;
    }
    if (r < 0) r = 0; else if (r > 31) r = 31;
    if (g < 0) g = 0; else if (g > 31) g = 31;
    if (b < 0) b = 0; else if (b > 31) b = 31;
    return (uint16_t)(r | (g << 5) | (b << 10));
}

static inline int mod5_fast(int tex5, int col8) {
#if PSYZ_USE_MOD5_LUT
    return (int)s_mod5_lut[tex5][(col8 >> 3) & 31];
#else
    int v = (tex5 * col8) >> 7;
    return (unsigned)v < 64u ? (int)sat5[v] : (v < 0 ? 0 : 31);
#endif
}

static inline uint16_t* rt_row_ptr(int y) {
    return s_rt_base + (size_t)(y - s_rt_y0) * (size_t)s_rt_stride - s_rt_x0;
}

static inline void put_texel(uint16_t* dst, uint16_t texel, int r8, int g8,
                             int b8, int semi, int abr) {
    if (texel == 0) return;
    if (r8 == 0x80 && g8 == 0x80 && b8 == 0x80) {
        if (semi && (texel & 0x8000)) {
            *dst = blend5551(*dst, texel & 0x1F, (texel >> 5) & 0x1F,
                             (texel >> 10) & 0x1F, abr);
        } else {
            *dst = texel;
        }
        return;
    }
    int r = mod5_fast(texel & 0x1F, r8);
    int g = mod5_fast((texel >> 5) & 0x1F, g8);
    int b = mod5_fast((texel >> 10) & 0x1F, b8);
    if (semi && (texel & 0x8000)) {
        *dst = blend5551(*dst, r, g, b, abr);
    } else {
        *dst = (uint16_t)(r | (g << 5) | (b << 10) | (texel & 0x8000));
    }
}

static inline void put_flat(uint16_t* dst, int r8, int g8, int b8, int semi,
                            int abr) {
    int r = r8 >> 3, g = g8 >> 3, b = b8 >> 3;
    if (semi) {
        *dst = blend5551(*dst, r, g, b, abr);
    } else {
        *dst = (uint16_t)(r | (g << 5) | (b << 10));
    }
}

/* ---- PIE-assisted span fill / blend / Gouraud helpers ------------------ */

static inline void IRAM_ATTR fill_span_u16(uint16_t* dst, uint16_t c, int n) {
    if (n <= 0) return;
#if PSYZ_USE_PIE
    if (n >= 16) {
        while (((uintptr_t)dst & 15u) && n > 0) {
            *dst++ = c;
            n--;
        }
        int blocks8 = n >> 3;
        if (blocks8 > 0) {
            psyz_pie_fill_u16_aligned(dst, c, blocks8);
            dst += blocks8 << 3;
            n &= 7;
        }
    }
#endif
    if (((uintptr_t)dst & 2u) && n > 0) {
        *dst++ = c;
        n--;
    }
    uint32_t cc = (uint32_t)c | ((uint32_t)c << 16);
    uint32_t* q = (uint32_t*)dst;
    for (int k = n >> 1; k > 0; k--) {
        *q++ = cc;
    }
    if (n & 1) {
        *(uint16_t*)q = c;
    }
}

static inline void IRAM_ATTR blend_span_flat(uint16_t* dst, int r5, int g5,
                                             int b5, int abr, int n) {
    if (n <= 0) return;
#if PSYZ_USE_PIE
    if (n >= 16) {
        while (((uintptr_t)dst & 15u) && n > 0) {
            *dst = blend5551(*dst, r5, g5, b5, abr);
            dst++;
            n--;
        }
        int blocks8 = n >> 3;
        if (blocks8 > 0) {
            psyz_pie_blend_flat_aligned(dst, r5, g5, b5, abr, blocks8);
            dst += blocks8 << 3;
            n &= 7;
        }
    }
#endif
    for (int k = 0; k < n; k++) {
        dst[k] = blend5551(dst[k], r5, g5, b5, abr);
    }
}

/* ---- Per-stripe primitive rasterizers (IRAM) --------------------------- */

static void IRAM_ATTR raster_tile_stripe(const RenderCmd* cmd, int sy0,
                                         int sy1) {
    int ya = cmd->miny > sy0 ? cmd->miny : sy0;
    int yb = cmd->maxy < sy1 ? cmd->maxy : sy1;
    if (ya > yb) return;

    int xa = cmd->v[0].x;
    int xb = cmd->v[1].x;
    int n = xb - xa + 1;
    if (n <= 0) return;

    int semi = (cmd->flags & RFLAG_SEMI) != 0;
    int r5 = cmd->v[0].r >> 3;
    int g5 = cmd->v[0].g >> 3;
    int b5 = cmd->v[0].b >> 3;
    if (!semi) {
        uint16_t c = (uint16_t)(r5 | (g5 << 5) | (b5 << 10));
        for (int y = ya; y <= yb; y++) {
            fill_span_u16(rt_row_ptr(y) + xa, c, n);
        }
    } else {
        int abr = (cmd->bpp_abr >> 2) & 3;
        for (int y = ya; y <= yb; y++) {
            blend_span_flat(rt_row_ptr(y) + xa, r5, g5, b5, abr, n);
        }
    }
}

static void IRAM_ATTR raster_sprite_stripe(const RenderCmd* cmd, int cid,
                                           int sy0, int sy1) {
    int ya = cmd->miny > sy0 ? cmd->miny : sy0;
    int yb = cmd->maxy < sy1 ? cmd->maxy : sy1;
    if (ya > yb) return;

    int x0 = cmd->v[0].x;
    int y0 = cmd->v[0].y;
    int w = cmd->v[1].x;
    int i0 = 0, i1 = w - 1;
    if (x0 + i0 < s_clip_x0) i0 = s_clip_x0 - x0;
    if (x0 + i1 > s_clip_x1) i1 = s_clip_x1 - x0;
    if (i0 > i1) return;

    int bpp = cmd->bpp_abr & 3;
    int abr = (cmd->bpp_abr >> 2) & 3;
    int semi = (cmd->flags & RFLAG_SEMI) != 0;
    int r8 = cmd->v[0].r, g8 = cmd->v[0].g, b8 = cmd->v[0].b;
    int u0 = cmd->v[0].u, v0 = cmd->v[0].v;
    int stride_shift = cmd->band_sh & 0xF;
    int v_base = ((cmd->band_sh >> 4) & 0xF) << 6;
    int unpacked8 = (cmd->flags & RFLAG_UNPACKED_8B) != 0;

    if (bpp == 0) {
        const UnpackedClut4* clut = clut4_get(cid, cmd->clut_id, cmd->clut_src);
        for (int y = ya; y <= yb; y++) {
            uint16_t* row = rt_row_ptr(y);
            int tv = (v0 + (y - y0)) & 0xFF;
            if (unpacked8) {
                int lv = (tv - v_base) & 63;
                const uint8_t* trow =
                    (const uint8_t*)cmd->page + ((size_t)lv << 8);
                for (int i = i0; i <= i1; i++) {
                    uint8_t idx = trow[(u0 + i) & 0xFF];
                    put_texel(&row[x0 + i], clut->raw[idx], r8, g8, b8, semi,
                              abr);
                }
            } else {
                int lv = tv - v_base;
                if (stride_shift == 6) lv &= 63;
                const uint16_t* trow =
                    (const uint16_t*)cmd->page + ((size_t)lv << stride_shift);
                for (int i = i0; i <= i1; i++) {
                    int u = (u0 + i) & 0xFF;
                    uint16_t hw = trow[u >> 2];
                    uint16_t tx = clut->raw[(hw >> ((u & 3) << 2)) & 0xF];
                    put_texel(&row[x0 + i], tx, r8, g8, b8, semi, abr);
                }
            }
        }
    } else if (bpp == 1) {
        const uint16_t* clut = clut8_get(cid, cmd->clut_id, cmd->clut_src);
        const uint16_t* page = (const uint16_t*)cmd->page;
        for (int y = ya; y <= yb; y++) {
            uint16_t* row = rt_row_ptr(y);
            int tv = (v0 + (y - y0)) & 0xFF;
            const uint16_t* trow = page + ((size_t)tv << 10);
            for (int i = i0; i <= i1; i++) {
                int u = (u0 + i) & 0xFF;
                uint16_t hw = trow[u >> 1];
                uint16_t tx = clut[(hw >> ((u & 1) << 3)) & 0xFF];
                put_texel(&row[x0 + i], tx, r8, g8, b8, semi, abr);
            }
        }
    } else {
        const uint16_t* page = (const uint16_t*)cmd->page;
        for (int y = ya; y <= yb; y++) {
            uint16_t* row = rt_row_ptr(y);
            int tv = (v0 + (y - y0)) & 0xFF;
            const uint16_t* trow = page + ((size_t)tv << 10);
            for (int i = i0; i <= i1; i++) {
                put_texel(&row[x0 + i], trow[(u0 + i) & 0xFF], r8, g8, b8, semi,
                          abr);
            }
        }
    }
}

static void IRAM_ATTR raster_line_stripe(const RenderCmd* cmd, int sy0,
                                         int sy1) {
    int x0 = cmd->v[0].x, y0 = cmd->v[0].y;
    int x1 = cmd->v[1].x, y1 = cmd->v[1].y;
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int steps = dx > -dy ? dx : -dy;
    if (steps == 0) steps = 1;
    int semi = (cmd->flags & RFLAG_SEMI) != 0;
    int abr = (cmd->bpp_abr >> 2) & 3;
    int r0 = cmd->v[0].r, g0 = cmd->v[0].g, b0 = cmd->v[0].b;
    int dr = (int)cmd->v[1].r - r0;
    int dg = (int)cmd->v[1].g - g0;
    int db = (int)cmd->v[1].b - b0;

    for (int i = 0;; i++) {
        if (y0 >= sy0 && y0 <= sy1 && x0 >= s_clip_x0 && x0 <= s_clip_x1) {
            int r = r0 + dr * i / steps;
            int g = g0 + dg * i / steps;
            int b = b0 + db * i / steps;
            put_flat(rt_row_ptr(y0) + x0, r, g, b, semi, abr);
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void IRAM_ATTR raster_tri_stripe(const RenderCmd* cmd, int cid, int sy0,
                                        int sy1) {
    int ya = cmd->miny > sy0 ? cmd->miny : sy0;
    int yb = cmd->maxy < sy1 ? cmd->maxy : sy1;
    if (ya > yb) return;

    const SV16* a = &cmd->v[0];
    const SV16* b = &cmd->v[1];
    const SV16* c = &cmd->v[2];
    int ax = a->x, ay = a->y;
    int bx = b->x, by = b->y;
    int cx = c->x, cy = c->y;
    int area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (area <= 0) return;

    int minx = ax < bx ? (ax < cx ? ax : cx) : (bx < cx ? bx : cx);
    int maxx = ax > bx ? (ax > cx ? ax : cx) : (bx > cx ? bx : cx);
    if (minx < s_clip_x0) minx = s_clip_x0;
    if (maxx > s_clip_x1) maxx = s_clip_x1;
    if (minx > maxx) return;

    int miny_full = cmd->miny;
    int dy_skip = ya - miny_full;

    int A0 = by - cy, B0 = cx - bx, C0 = bx * cy - by * cx;
    int A1 = cy - ay, B1 = ax - cx, C1 = cx * ay - cy * ax;
    int A2 = ay - by, B2 = bx - ax, C2 = ax * by - ay * bx;
    int bias0 = (A0 > 0 || (A0 == 0 && B0 > 0)) ? 0 : -1;
    int bias1 = (A1 > 0 || (A1 == 0 && B1 > 0)) ? 0 : -1;
    int bias2 = (A2 > 0 || (A2 == 0 && B2 > 0)) ? 0 : -1;

    /* Compute initial edge functions at miny_full for bit-exact multi-stripe
     * continuity, then step forward by dy_skip rows. */
    int w0_full = A0 * minx + B0 * miny_full + C0 + bias0;
    int w1_full = A1 * minx + B1 * miny_full + C1 + bias1;
    int w2_full = A2 * minx + B2 * miny_full + C2 + bias2;
    int e0r = w0_full - bias0;
    int e1r = w1_full - bias1;
    int e2r = w2_full - bias2;

    int w0row = w0_full + B0 * dy_skip;
    int w1row = w1_full + B1 * dy_skip;
    int w2row = w2_full + B2 * dy_skip;

    typedef long long s64;
    typedef int32_t fx;
    uint32_t inv32 = cmd->inv32;

#define DIV_SHIFT16(num)                                                       \
    (inv32 ? (fx)(((s64)(num) * (s64)inv32) >> 16)                             \
           : (fx)((((s64)(num)) << 16) / (s64)area))
#define GRAD_SETUP(p0, p1, p2, dx_out, dy_out, row_out)                        \
    do {                                                                       \
        s64 _nx = (s64)A0 * (p0) + (s64)A1 * (p1) + (s64)A2 * (p2);            \
        s64 _ny = (s64)B0 * (p0) + (s64)B1 * (p1) + (s64)B2 * (p2);            \
        s64 _nr = (s64)e0r * (p0) + (s64)e1r * (p1) + (s64)e2r * (p2);         \
        (dx_out) = DIV_SHIFT16(_nx);                                           \
        (dy_out) = DIV_SHIFT16(_ny);                                           \
        (row_out) = DIV_SHIFT16(_nr) + (dy_out) * dy_skip;                     \
    } while (0)

    int textured = (cmd->flags & RFLAG_TEXTURED) != 0;
    int semi = (cmd->flags & RFLAG_SEMI) != 0;
    int gouraud = (cmd->flags & RFLAG_GOURAUD) != 0;
    int bpp = cmd->bpp_abr & 3;
    int abr = (cmd->bpp_abr >> 2) & 3;

    fx rrow = 0, grow = 0, brow = 0, urow = 0, vrow = 0;
    fx rdx = 0, rdy = 0, gdx = 0, gdy = 0, bdx = 0, bdy = 0;
    fx udx = 0, udy = 0, vdx = 0, vdy = 0;
    if (gouraud) {
        GRAD_SETUP(a->r, b->r, c->r, rdx, rdy, rrow);
        GRAD_SETUP(a->g, b->g, c->g, gdx, gdy, grow);
        GRAD_SETUP(a->b, b->b, c->b, bdx, bdy, brow);
    }
    if (textured) {
        GRAD_SETUP(a->u, b->u, c->u, udx, udy, urow);
        GRAD_SETUP(a->v, b->v, c->v, vdx, vdy, vrow);
    }
#undef GRAD_SETUP
#undef DIV_SHIFT16

#define COMPUTE_SPAN()                                                         \
    int xl = minx, xr = maxx;                                                  \
    {                                                                          \
        int we[3] = {w0row, w1row, w2row};                                     \
        int Ae[3] = {A0, A1, A2};                                              \
        int empty = 0;                                                         \
        for (int e = 0; e < 3; e++) {                                          \
            int w = we[e], A = Ae[e];                                          \
            if (A == 0) {                                                      \
                if (w < 0) { empty = 1; break; }                               \
            } else if (A > 0) {                                                \
                if (w < 0) {                                                   \
                    int x = minx + (-w + A - 1) / A;                           \
                    if (x > xl) xl = x;                                        \
                }                                                              \
            } else {                                                           \
                if (w < 0) { empty = 1; break; }                               \
                int x = minx + w / (-A);                                       \
                if (x < xr) xr = x;                                            \
            }                                                                  \
        }                                                                      \
        if (empty || xl > xr) continue;                                        \
    }

    /* ---- Fast path 1: Opaque untextured triangles (PIE for n >= 32) ---- */
    if (!textured && !semi) {
        if (!gouraud) {
            uint16_t c16 = (uint16_t)((a->r >> 3) | ((a->g >> 3) << 5) |
                                      ((a->b >> 3) << 10));
            for (int y = ya; y <= yb;
                 y++, w0row += B0, w1row += B1, w2row += B2) {
                COMPUTE_SPAN();
                fill_span_u16(rt_row_ptr(y) + xl, c16, xr - xl + 1);
            }
        } else {
            for (int y = ya; y <= yb; y++, w0row += B0, w1row += B1,
                     w2row += B2, rrow += rdy, grow += gdy, brow += bdy) {
                COMPUTE_SPAN();
                int dx0 = xl - minx;
                fx ri = rrow + (fx)dx0 * rdx;
                fx gi = grow + (fx)dx0 * gdx;
                fx bi = brow + (fx)dx0 * bdx;
                uint16_t* p = rt_row_ptr(y) + xl;
                int n = xr - xl + 1;
#if PSYZ_USE_PIE
                if (n >= 32) {
                    while (((uintptr_t)p & 15u) && n > 0) {
                        *p++ = (uint16_t)((((unsigned)ri >> 19) & 0x1F) |
                                          ((((unsigned)gi >> 19) & 0x1F) << 5) |
                                          ((((unsigned)bi >> 19) & 0x1F) << 10));
                        ri += rdx; gi += gdx; bi += bdx;
                        n--;
                    }
                    int blocks8 = n >> 3;
                    if (blocks8 > 0) {
                        psyz_pie_gouraud_span_aligned(p, ri, gi, bi, rdx, gdx,
                                                      bdx, blocks8);
                        int step = blocks8 << 3;
                        p += step;
                        ri += rdx * step;
                        gi += gdx * step;
                        bi += bdx * step;
                        n &= 7;
                    }
                }
#endif
                for (int k = 0; k < n; k++) {
                    p[k] = (uint16_t)((((unsigned)ri >> 19) & 0x1F) |
                                      ((((unsigned)gi >> 19) & 0x1F) << 5) |
                                      ((((unsigned)bi >> 19) & 0x1F) << 10));
                    ri += rdx; gi += gdx; bi += bdx;
                }
            }
        }
        return;
    }

    /* ---- Fast path 2: Semi-transparent flat untextured (PIE blend) ----- */
    if (!textured && semi && !gouraud) {
        int r5 = a->r >> 3, g5 = a->g >> 3, b5 = a->b >> 3;
        for (int y = ya; y <= yb;
             y++, w0row += B0, w1row += B1, w2row += B2) {
            COMPUTE_SPAN();
            blend_span_flat(rt_row_ptr(y) + xl, r5, g5, b5, abr, xr - xl + 1);
        }
        return;
    }

    /* ---- Fast path 3: Opaque 4bpp textured (L3_clean: 1 px/iter) ------- */
    if (textured && !semi && bpp == 0) {
        const UnpackedClut4* clut = clut4_get(cid, cmd->clut_id, cmd->clut_src);
        const uint16_t* clut_raw = clut->raw;
        const uint8_t* cr = clut->r;
        const uint8_t* cg = clut->g;
        const uint8_t* cb = clut->b;
        const uint16_t* cstp = clut->stp;
        int unpacked8 = (cmd->flags & RFLAG_UNPACKED_8B) != 0;
        int stride_shift = cmd->band_sh & 0xF;
        int v_base = ((cmd->band_sh >> 4) & 0xF) << 6;
        int neutral = (cmd->flags & RFLAG_NEUTRAL_COL) != 0;

        if (unpacked8) {
            /* 8bpp pre-unpacked SRAM band: single `lbu` per texel! */
            const uint8_t* page8 = (const uint8_t*)cmd->page;
            for (int y = ya; y <= yb; y++, w0row += B0, w1row += B1,
                     w2row += B2, rrow += rdy, grow += gdy, brow += bdy,
                     urow += udy, vrow += vdy) {
                COMPUTE_SPAN();
                int dx0 = xl - minx;
                fx ui = urow + (fx)dx0 * udx;
                fx vi = vrow + (fx)dx0 * vdx;
                uint16_t* dst = rt_row_ptr(y) + xl;
                int n = xr - xl + 1;
                if (gouraud) {
                    fx ri = rrow + (fx)dx0 * rdx;
                    fx gi = grow + (fx)dx0 * gdx;
                    fx bi = brow + (fx)dx0 * bdx;
                    for (int k = 0; k < n; k++) {
                        int u = (ui >> 16) & 0xFF;
                        int lv = (((vi >> 16) & 0xFF) - v_base) & 63;
                        uint8_t idx = page8[(lv << 8) + u];
                        if (clut_raw[idx]) {
                            int r8 = ri >> 16;
                            int g8 = gi >> 16;
                            int b8 = bi >> 16;
                            if (r8 < 0) r8 = 0; else if (r8 > 255) r8 = 255;
                            if (g8 < 0) g8 = 0; else if (g8 > 255) g8 = 255;
                            if (b8 < 0) b8 = 0; else if (b8 > 255) b8 = 255;
                            int r = mod5_fast(cr[idx], r8);
                            int g = mod5_fast(cg[idx], g8);
                            int b = mod5_fast(cb[idx], b8);
                            dst[k] = (uint16_t)(r | (g << 5) | (b << 10) |
                                                cstp[idx]);
                        }
                        ri += rdx; gi += gdx; bi += bdx;
                        ui += udx; vi += vdx;
                    }
                } else if (neutral) {
                    for (int k = 0; k < n; k++) {
                        int u = (ui >> 16) & 0xFF;
                        int lv = (((vi >> 16) & 0xFF) - v_base) & 63;
                        uint16_t tx = clut_raw[page8[(lv << 8) + u]];
                        if (tx) dst[k] = tx;
                        ui += udx; vi += vdx;
                    }
                } else {
                    int r8 = a->r, g8 = a->g, b8 = a->b;
                    for (int k = 0; k < n; k++) {
                        int u = (ui >> 16) & 0xFF;
                        int lv = (((vi >> 16) & 0xFF) - v_base) & 63;
                        uint8_t idx = page8[(lv << 8) + u];
                        if (clut_raw[idx]) {
                            int r = mod5_fast(cr[idx], r8);
                            int g = mod5_fast(cg[idx], g8);
                            int b = mod5_fast(cb[idx], b8);
                            dst[k] = (uint16_t)(r | (g << 5) | (b << 10) |
                                                cstp[idx]);
                        }
                        ui += udx; vi += vdx;
                    }
                }
            }
        } else {
            /* Packed 4bpp (either 64-hw SRAM band or 1024-hw PSRAM page) */
            const uint16_t* page16 = (const uint16_t*)cmd->page;
            for (int y = ya; y <= yb; y++, w0row += B0, w1row += B1,
                     w2row += B2, rrow += rdy, grow += gdy, brow += bdy,
                     urow += udy, vrow += vdy) {
                COMPUTE_SPAN();
                int dx0 = xl - minx;
                fx ui = urow + (fx)dx0 * udx;
                fx vi = vrow + (fx)dx0 * vdx;
                uint16_t* dst = rt_row_ptr(y) + xl;
                int n = xr - xl + 1;
                if (gouraud) {
                    fx ri = rrow + (fx)dx0 * rdx;
                    fx gi = grow + (fx)dx0 * gdx;
                    fx bi = brow + (fx)dx0 * bdx;
                    for (int k = 0; k < n; k++) {
                        int u = (ui >> 16) & 0xFF;
                        int v = (vi >> 16) & 0xFF;
                        int lv = v - v_base;
                        if (stride_shift == 6) lv &= 63;
                        uint16_t hw = page16[(lv << stride_shift) + (u >> 2)];
                        int idx = (hw >> ((u & 3) << 2)) & 0xF;
                        if (clut_raw[idx]) {
                            int r8 = ri >> 16;
                            int g8 = gi >> 16;
                            int b8 = bi >> 16;
                            if (r8 < 0) r8 = 0; else if (r8 > 255) r8 = 255;
                            if (g8 < 0) g8 = 0; else if (g8 > 255) g8 = 255;
                            if (b8 < 0) b8 = 0; else if (b8 > 255) b8 = 255;
                            int r = mod5_fast(cr[idx], r8);
                            int g = mod5_fast(cg[idx], g8);
                            int b = mod5_fast(cb[idx], b8);
                            dst[k] = (uint16_t)(r | (g << 5) | (b << 10) |
                                                cstp[idx]);
                        }
                        ri += rdx; gi += gdx; bi += bdx;
                        ui += udx; vi += vdx;
                    }
                } else if (neutral) {
                    for (int k = 0; k < n; k++) {
                        int u = (ui >> 16) & 0xFF;
                        int v = (vi >> 16) & 0xFF;
                        int lv = v - v_base;
                        if (stride_shift == 6) lv &= 63;
                        uint16_t hw = page16[(lv << stride_shift) + (u >> 2)];
                        uint16_t tx = clut_raw[(hw >> ((u & 3) << 2)) & 0xF];
                        if (tx) dst[k] = tx;
                        ui += udx; vi += vdx;
                    }
                } else {
                    int r8 = a->r, g8 = a->g, b8 = a->b;
                    for (int k = 0; k < n; k++) {
                        int u = (ui >> 16) & 0xFF;
                        int v = (vi >> 16) & 0xFF;
                        int lv = v - v_base;
                        if (stride_shift == 6) lv &= 63;
                        uint16_t hw = page16[(lv << stride_shift) + (u >> 2)];
                        int idx = (hw >> ((u & 3) << 2)) & 0xF;
                        if (clut_raw[idx]) {
                            int r = mod5_fast(cr[idx], r8);
                            int g = mod5_fast(cg[idx], g8);
                            int b = mod5_fast(cb[idx], b8);
                            dst[k] = (uint16_t)(r | (g << 5) | (b << 10) |
                                                cstp[idx]);
                        }
                        ui += udx; vi += vdx;
                    }
                }
            }
        }
        return;
    }

    /* ---- Generic path (semi-transparent textured, 8bpp/15bpp, semi-G) -- */
    const UnpackedClut4* clut4 =
        (textured && bpp == 0) ? clut4_get(cid, cmd->clut_id, cmd->clut_src)
                               : NULL;
    const uint16_t* clut8 =
        (textured && bpp == 1) ? clut8_get(cid, cmd->clut_id, cmd->clut_src)
                               : NULL;
    int unpacked8 = (cmd->flags & RFLAG_UNPACKED_8B) != 0;
    int stride_shift = cmd->band_sh & 0xF;
    int v_base = ((cmd->band_sh >> 4) & 0xF) << 6;

    for (int y = ya; y <= yb; y++, w0row += B0, w1row += B1, w2row += B2,
             rrow += rdy, grow += gdy, brow += bdy, urow += udy, vrow += vdy) {
        COMPUTE_SPAN();
        int dx0 = xl - minx;
        fx ri = rrow + (fx)dx0 * rdx;
        fx gi = grow + (fx)dx0 * gdx;
        fx bi = brow + (fx)dx0 * bdx;
        fx ui = urow + (fx)dx0 * udx;
        fx vi = vrow + (fx)dx0 * vdx;
        uint16_t* row = rt_row_ptr(y);
        for (int x = xl; x <= xr; x++, ri += rdx, gi += gdx, bi += bdx,
                 ui += udx, vi += vdx) {
            int r8 = a->r, g8 = a->g, b8 = a->b;
            if (gouraud) {
                r8 = (int)(ri >> 16);
                g8 = (int)(gi >> 16);
                b8 = (int)(bi >> 16);
                if (r8 < 0) r8 = 0; else if (r8 > 255) r8 = 255;
                if (g8 < 0) g8 = 0; else if (g8 > 255) g8 = 255;
                if (b8 < 0) b8 = 0; else if (b8 > 255) b8 = 255;
            }
            if (textured) {
                int u = (ui >> 16) & 0xFF;
                int v = (vi >> 16) & 0xFF;
                uint16_t tx;
                if (bpp == 0) {
                    if (unpacked8) {
                        int lv = (v - v_base) & 63;
                        tx = clut4->raw[((const uint8_t*)cmd->page)[(lv << 8) + u]];
                    } else {
                        int lv = v - v_base;
                        if (stride_shift == 6) lv &= 63;
                        uint16_t hw =
                            ((const uint16_t*)cmd->page)[(lv << stride_shift) +
                                                         (u >> 2)];
                        tx = clut4->raw[(hw >> ((u & 3) << 2)) & 0xF];
                    }
                } else if (bpp == 1) {
                    uint16_t hw =
                        ((const uint16_t*)cmd->page)[(v << 10) + (u >> 1)];
                    tx = clut8[(hw >> ((u & 1) << 3)) & 0xFF];
                } else {
                    tx = ((const uint16_t*)cmd->page)[(v << 10) + u];
                }
                put_texel(&row[x], tx, r8, g8, b8, semi, abr);
            } else {
                put_flat(&row[x], r8, g8, b8, semi, abr);
            }
        }
    }
#undef COMPUTE_SPAN
}

/* ---- Work-stealing stripe drain & Core 1 worker ------------------------ */

static void IRAM_ATTR drain_stripes(int cid) {
    int n_cmds = s_cmd_count;
    int n_stripes = s_num_stripes;
    while (1) {
        int s = __atomic_fetch_add(&s_next_stripe, 1, __ATOMIC_ACQ_REL);
        if (s >= n_stripes) break;
        int sy0 = s_stripes[s].sy0;
        int sy1 = s_stripes[s].sy1;
        for (int i = 0; i < n_cmds; i++) {
            const RenderCmd* cmd = &s_cmds[i];
            if (cmd->maxy < sy0 || cmd->miny > sy1) continue;
            switch (cmd->type) {
            case RCMD_TRI:
                raster_tri_stripe(cmd, cid, sy0, sy1);
                break;
            case RCMD_TILE:
                raster_tile_stripe(cmd, sy0, sy1);
                break;
            case RCMD_SPRITE:
                raster_sprite_stripe(cmd, cid, sy0, sy1);
                break;
            case RCMD_LINE:
                raster_line_stripe(cmd, sy0, sy1);
                break;
            }
        }
    }
}

#if PSYZ_USE_DUAL_CORE
static void IRAM_ATTR raster_worker_task(void* arg) {
    (void)arg;
    while (1) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        drain_stripes(1);
        __atomic_store_n(&s_worker_done, 1, __ATOMIC_RELEASE);
    }
}
#endif

/* ---- SRAM Hot-Framebuffer management ----------------------------------- */

void Psyz_P4_FlushHotFbToVram(void) {
    if (!s_hot_fb || !s_hot_valid || !s_hot_dirty) {
        return;
    }
    if (!psyz_p4_dma2d_sram_to_vram(s_hot_fb, s_hot_w, s_hot_h, s_vram,
                                    s_hot_x0, s_hot_y0)) {
        for (int y = 0; y < s_hot_h; y++) {
            memcpy(s_vram + (size_t)(s_hot_y0 + y) * VRAM_W + s_hot_x0,
                   s_hot_fb + (size_t)y * (size_t)s_hot_w,
                   (size_t)s_hot_w * sizeof(uint16_t));
        }
    }
    s_hot_dirty = false;
}

static bool hot_fb_overlaps_rect(int x, int y, int w, int h) {
    if (!s_hot_valid || w <= 0 || h <= 0) return false;
    return (x < s_hot_x0 + s_hot_w) && (x + w > s_hot_x0) &&
           (y < s_hot_y0 + s_hot_h) && (y + h > s_hot_y0);
}

static void prepare_render_target(void) {
#if PSYZ_USE_HOT_FB
    int cw = s_clip_x1 - s_clip_x0 + 1;
    int ch = s_clip_y1 - s_clip_y0 + 1;
    if (s_hot_fb && cw > 0 && ch > 0 && cw <= HOT_FB_MAX_W &&
        ch <= HOT_FB_MAX_H && s_clip_x0 >= 0 && s_clip_y0 >= 0 &&
        s_clip_x1 < VRAM_W && s_clip_y1 < VRAM_H) {
        /* Align hot-FB width to multiple of 8 pixels for PIE 128-bit scanout */
        int aligned_w = (cw + 7) & ~7;
        if (s_clip_x0 + aligned_w > VRAM_W) aligned_w = cw;
        if (aligned_w > HOT_FB_MAX_W) aligned_w = HOT_FB_MAX_W;

        bool same_region = s_hot_valid && (s_hot_x0 == s_clip_x0) &&
                           (s_hot_y0 == s_clip_y0) && (s_hot_w == aligned_w) &&
                           (s_hot_h == ch);
        if (!same_region) {
            Psyz_P4_FlushHotFbToVram();
            s_hot_x0 = s_clip_x0;
            s_hot_y0 = s_clip_y0;
            s_hot_w = aligned_w;
            s_hot_h = ch;
            s_hot_valid = true;

            /* Skip VRAM->SRAM load if first command overwrites the whole FB */
            bool full_overwrite = false;
            if (s_cmd_count > 0 && s_cmds[0].type == RCMD_TILE &&
                !(s_cmds[0].flags & RFLAG_SEMI) &&
                s_cmds[0].v[0].x <= s_clip_x0 &&
                s_cmds[0].v[1].x >= s_clip_x1 &&
                s_cmds[0].miny <= s_clip_y0 && s_cmds[0].maxy >= s_clip_y1) {
                full_overwrite = true;
            }
            if (!full_overwrite) {
                if (!psyz_p4_dma2d_vram_to_sram(s_vram, s_hot_x0, s_hot_y0,
                                                s_hot_fb, s_hot_w, s_hot_h)) {
                    for (int y = 0; y < s_hot_h; y++) {
                        memcpy(s_hot_fb + (size_t)y * (size_t)s_hot_w,
                               s_vram + (size_t)(s_hot_y0 + y) * VRAM_W +
                                   s_hot_x0,
                               (size_t)s_hot_w * sizeof(uint16_t));
                    }
                }
            }
        }
        s_rt_base = s_hot_fb;
        s_rt_x0 = s_hot_x0;
        s_rt_y0 = s_hot_y0;
        s_rt_stride = s_hot_w;
        s_hot_dirty = true;
        return;
    }
#endif
    /* Direct PSRAM VRAM target */
    Psyz_P4_FlushHotFbToVram();
    s_rt_base = s_vram;
    s_rt_x0 = 0;
    s_rt_y0 = 0;
    s_rt_stride = VRAM_W;
}

static void flush_render_batch(void) {
    if (s_cmd_count <= 0) return;

    prepare_render_target();

    /* Partition active clip height into dynamic horizontal stripes */
    int h = s_clip_y1 - s_clip_y0 + 1;
    if (h <= 0) {
        s_cmd_count = 0;
        psyz_p4_tcache_unpin_all();
        return;
    }

    int stripe_h = PSYZ_STRIPE_ROWS;
    if (stripe_h < 4) stripe_h = 4;
    int n_stripes = (h + stripe_h - 1) / stripe_h;
    if (n_stripes > MAX_RAST_STRIPES) {
        n_stripes = MAX_RAST_STRIPES;
        stripe_h = (h + n_stripes - 1) / n_stripes;
    }
    int y = s_clip_y0;
    s_num_stripes = 0;
    while (y <= s_clip_y1 && s_num_stripes < MAX_RAST_STRIPES) {
        int y_end = y + stripe_h - 1;
        if (y_end > s_clip_y1) y_end = s_clip_y1;
        s_stripes[s_num_stripes].sy0 = (int16_t)y;
        s_stripes[s_num_stripes].sy1 = (int16_t)y_end;
        s_num_stripes++;
        y = y_end + 1;
    }

    __atomic_store_n(&s_next_stripe, 0, __ATOMIC_RELEASE);

#if PSYZ_USE_DUAL_CORE
    if (s_worker_task && s_num_stripes > 1 && s_cmd_count >= 4) {
        __atomic_store_n(&s_worker_done, 0, __ATOMIC_RELEASE);
        xTaskNotifyGive(s_worker_task);
        drain_stripes(0);
        while (!__atomic_load_n(&s_worker_done, __ATOMIC_ACQUIRE)) {
            /* Short spin until Core 1 finishes its last 12-row stripe */
        }
    } else
#endif
    {
        drain_stripes(0);
    }

    s_cmd_count = 0;
    psyz_p4_tcache_unpin_all();
}

/* ---- Primitive command recording --------------------------------------- */

static void resolve_tex_for_cmd(RenderCmd* cmd, uint16_t tpage, uint16_t clut,
                                int min_v, int max_v) {
    int bpp = (tpage >> 7) & 3;
    int abr = (tpage >> 5) & 3;
    int px = (tpage & 0xF) * 64;
    int py = ((tpage >> 4) & 1) * 256;

    cmd->bpp_abr = (uint8_t)((bpp & 3) | ((abr & 3) << 2));
    cmd->clut_id = clut;
    cmd->clut_src =
        s_vram + (size_t)((clut >> 6) & 0x1FF) * VRAM_W + (clut & 0x3F) * 16;

    /* Try pinning a single 64-row 4bpp band in internal HP SRAM via 2D-DMA */
    if (bpp == 0 && ((min_v >> 6) == (max_v >> 6))) {
        int band = (min_v >> 6) & 3;
        PsyzP4TexBand tb;
        if (psyz_p4_tcache_pin_4bpp_band(s_vram, tpage & 0x1F, band, &tb)) {
            cmd->page = tb.data;
            if (tb.is_unpacked_8bpp) {
                cmd->flags |= RFLAG_UNPACKED_8B;
                cmd->band_sh = (uint8_t)(8 | ((band & 3) << 4));
            } else {
                cmd->band_sh = (uint8_t)(6 | ((band & 3) << 4));
            }
            return;
        }
    }

    /* Fallback: direct PSRAM VRAM texture page */
    cmd->page = s_vram + (size_t)py * VRAM_W + px;
    cmd->band_sh = 10; /* stride_shift = 10 (1024 halfwords), v_base = 0 */
}

static void record_tri(const SV16* a, const SV16* b, const SV16* c,
                       int textured, uint16_t tpage, uint16_t clut, int semi,
                       int gouraud) {
    int ax = a->x + st.ox, ay = a->y + st.oy;
    int bx = b->x + st.ox, by = b->y + st.oy;
    int cx = c->x + st.ox, cy = c->y + st.oy;

    int area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (area == 0) return;

    SV16 va = *a, vb = *b, vc = *c;
    va.x = (int16_t)ax; va.y = (int16_t)ay;
    vb.x = (int16_t)bx; vb.y = (int16_t)by;
    vc.x = (int16_t)cx; vc.y = (int16_t)cy;
    if (area < 0) {
        SV16 tmp = vb; vb = vc; vc = tmp;
        area = -area;
    }

    int minx = va.x < vb.x ? (va.x < vc.x ? va.x : vc.x)
                           : (vb.x < vc.x ? vb.x : vc.x);
    int maxx = va.x > vb.x ? (va.x > vc.x ? va.x : vc.x)
                           : (vb.x > vc.x ? vb.x : vc.x);
    int miny = va.y < vb.y ? (va.y < vc.y ? va.y : vc.y)
                           : (vb.y < vc.y ? vb.y : vc.y);
    int maxy = va.y > vb.y ? (va.y > vc.y ? va.y : vc.y)
                           : (vb.y > vc.y ? vb.y : vc.y);

    /* PSX GPU drops polygons wider than 1023 or taller than 511 */
    if ((maxx - minx) > 1023 || (maxy - miny) > 511) return;

    if (minx < st.x0) minx = st.x0;
    if (maxx > st.x1) maxx = st.x1;
    if (miny < st.y0) miny = st.y0;
    if (maxy > st.y1) maxy = st.y1;
    if (minx > maxx || miny > maxy) return;

    if (s_cmd_count >= MAX_RENDER_CMDS) {
        flush_render_batch();
    }
    if (s_cmd_count == 0) {
        s_clip_x0 = st.x0; s_clip_y0 = st.y0;
        s_clip_x1 = st.x1; s_clip_y1 = st.y1;
    }

    RenderCmd* cmd = &s_cmds[s_cmd_count++];
    cmd->type = RCMD_TRI;
    cmd->v[0] = va;
    cmd->v[1] = vb;
    cmd->v[2] = vc;
    cmd->miny = (int16_t)miny;
    cmd->maxy = (int16_t)maxy;
    cmd->inv32 = (area > 1 && area < 0x100000)
                     ? (uint32_t)(((1ULL << 32) + ((uint32_t)area >> 1)) /
                                  (uint32_t)area)
                     : 0u;
    cmd->flags = (uint8_t)((textured ? RFLAG_TEXTURED : 0) |
                           (semi ? RFLAG_SEMI : 0) |
                           (gouraud ? RFLAG_GOURAUD : 0) |
                           (!gouraud && va.r == 0x80 && va.g == 0x80 &&
                                    va.b == 0x80
                                ? RFLAG_NEUTRAL_COL
                                : 0));

    if (textured) {
        int min_v = va.v < vb.v ? (va.v < vc.v ? va.v : vc.v)
                                : (vb.v < vc.v ? vb.v : vc.v);
        int max_v = va.v > vb.v ? (va.v > vc.v ? va.v : vc.v)
                                : (vb.v > vc.v ? vb.v : vc.v);
        resolve_tex_for_cmd(cmd, tpage, clut, min_v, max_v);
    } else {
        cmd->page = NULL;
        cmd->clut_src = NULL;
        cmd->clut_id = 0;
        cmd->bpp_abr = (uint8_t)(((tpage >> 5) & 3) << 2);
        cmd->band_sh = 0;
    }
}

/* ---- Public initialization & scanout API ------------------------------- */

void Psyz_P4_GpuInit(void) {
    if (s_gpu_inited) return;
    s_gpu_inited = true;

    s_vram = g_RawVram;
    clut_cache_flush_all();
#if PSYZ_USE_MOD5_LUT
    init_mod5_lut();
#endif

#if PSYZ_USE_HOT_FB
    /* Allocate the contiguous 150 KiB SRAM Hot-FB BEFORE tcache slices up
     * internal HP SRAM into 8-16 KiB bands. */
    size_t free_int =
        heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (free_int >= HOT_FB_BYTES + (96 * 1024)) {
        s_hot_fb = heap_caps_aligned_calloc(
            128, 1, HOT_FB_BYTES,
            MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT);
    }
    ESP_LOGI(TAG, "SRAM Hot-FB: %s (%u KiB)",
             s_hot_fb ? "ENABLED" : "disabled (fallback PSRAM)",
             (unsigned)(HOT_FB_BYTES / 1024));
#endif

    psyz_p4_dma2d_init();

#if PSYZ_USE_DUAL_CORE
    if (!s_worker_task) {
        BaseType_t ok = xTaskCreatePinnedToCore(
            raster_worker_task, "psyz_rast1", 4096, NULL, PSYZ_WORKER_PRIO,
            &s_worker_task, 1);
        ESP_LOGI(TAG, "Dual-core dynamic stripe worker (Core 1, prio=%d, "
                      "stripe=%d rows): %s",
                 PSYZ_WORKER_PRIO, PSYZ_STRIPE_ROWS,
                 ok == pdPASS ? "READY" : "FAILED");
    }
#endif
}

void Psyz_P4_ScanoutRgb565(uint16_t* dst_rgb565, int x, int y, int w, int h) {
    if (!dst_rgb565 || w <= 0 || h <= 0) return;
    if (!s_gpu_inited) Psyz_P4_GpuInit();

    const uint16_t* src_base = s_vram;
    int src_stride = VRAM_W;
    int sx = x, sy = y;

    if (s_hot_fb && s_hot_valid && x >= s_hot_x0 && y >= s_hot_y0 &&
        x + w <= s_hot_x0 + s_hot_w && y + h <= s_hot_y0 + s_hot_h) {
        /* Direct zero-PSRAM-read scanout from internal HP SRAM Hot-FB! */
        src_base = s_hot_fb;
        src_stride = s_hot_w;
        sx = x - s_hot_x0;
        sy = y - s_hot_y0;
    } else if (s_hot_dirty) {
        Psyz_P4_FlushHotFbToVram();
    }

    for (int row = 0; row < h; row++) {
        const uint16_t* sp =
            src_base + (size_t)(sy + row) * (size_t)src_stride + sx;
        uint16_t* dp = dst_rgb565 + (size_t)row * (size_t)w;
        int n = w;
#if PSYZ_USE_PIE
        if ((((uintptr_t)sp | (uintptr_t)dp) & 15u) == 0u && n >= 8) {
            int blocks8 = n >> 3;
            psyz_pie_bgr555_to_rgb565_aligned(sp, dp, blocks8);
            int done = blocks8 << 3;
            sp += done;
            dp += done;
            n &= 7;
        }
#endif
        for (int i = 0; i < n; i++) {
            uint16_t p = sp[i];
            uint16_t r = (uint16_t)((p & 0x001Fu) << 11);
            uint16_t g5 = (uint16_t)((p & 0x03E0u) << 1);
            uint16_t g0 = (uint16_t)((p & 0x0200u) >> 4);
            uint16_t b = (uint16_t)((p & 0x7C00u) >> 10);
            dp[i] = (uint16_t)(r | g5 | g0 | b);
        }
    }
}

void Psyz_P4_GetDisplayWindow(int* x, int* y, int* w, int* h, int* enabled) {
    if (x) *x = display_area_px.x;
    if (y) *y = display_area_px.y;
    if (w) *w = display_size_px.x;
    if (h) *h = display_size_px.y;
    if (enabled) *enabled = display_enabled;
}

/* ---- PsyZ Draw_* backend interface (`draw.h`) -------------------------- */

void Draw_SetTexpageMode(ParamDrawTexpageMode* p) {
    cur_tpage = (*(unsigned short*)p) & 0x1FF;
}

void Draw_SetTextureWindow(unsigned int mask_x, unsigned int mask_y,
                           unsigned int off_x, unsigned int off_y) {
    (void)mask_x; (void)mask_y; (void)off_x; (void)off_y;
}

void Draw_SetMask(int bit0, int bit1) { (void)bit0; (void)bit1; }

void Draw_SetAreaStart(int x, int y) {
    if (st.x0 != x || st.y0 != y) {
        flush_render_batch();
        st.x0 = x;
        st.y0 = y;
    }
}

void Draw_SetAreaEnd(int x, int y) {
    if (st.x1 != x || st.y1 != y) {
        flush_render_batch();
        st.x1 = x;
        st.y1 = y;
    }
}

void Draw_SetOffset(int x, int y) {
    x %= VRAM_W;
    y %= VRAM_H;
    if (x < 0) x += VRAM_W;
    if (y < 0) y += VRAM_H;
    st.ox = x;
    st.oy = y;
}

void Draw_ClearImage(RECT* rect, u_char r, u_char g, u_char b) {
    if (!s_gpu_inited) Psyz_P4_GpuInit();
    if (rect->w <= 0 || rect->h <= 0) return;

    flush_render_batch();
    clut_cache_flush_all();
    psyz_p4_tcache_invalidate_rect(rect->x, rect->y, rect->w, rect->h);

    int w = rect->w > VRAM_W ? VRAM_W : rect->w;
    int h = rect->h > VRAM_H ? VRAM_H : rect->h;
    uint16_t c = (uint16_t)((r >> 3) | ((g >> 3) << 5) | ((b >> 3) << 10));

    /* Fast path: if clear lands completely inside SRAM Hot-FB, fill it directly */
    if (s_hot_fb && s_hot_valid && rect->x >= s_hot_x0 && rect->y >= s_hot_y0 &&
        rect->x + w <= s_hot_x0 + s_hot_w && rect->y + h <= s_hot_y0 + s_hot_h) {
        int lx = rect->x - s_hot_x0;
        int ly = rect->y - s_hot_y0;
        for (int y = 0; y < h; y++) {
            fill_span_u16(s_hot_fb + (size_t)(ly + y) * (size_t)s_hot_w + lx, c,
                          w);
        }
        s_hot_dirty = true;
        return;
    }

    if (hot_fb_overlaps_rect(rect->x, rect->y, w, h)) {
        Psyz_P4_FlushHotFbToVram();
        s_hot_valid = false;
    }

    if (rect->x >= 0 && rect->y >= 0 && rect->x + w <= VRAM_W &&
        rect->y + h <= VRAM_H) {
        for (int y = 0; y < h; y++) {
            fill_span_u16(s_vram + (size_t)(rect->y + y) * VRAM_W + rect->x, c,
                          w);
        }
    } else {
        for (int y = 0; y < h; y++) {
            uint16_t* row = s_vram + ((rect->y + y) & (VRAM_H - 1)) * VRAM_W;
            for (int x = 0; x < w; x++) {
                row[(rect->x + x) & (VRAM_W - 1)] = c;
            }
        }
    }
}

void Draw_LoadImage(RECT* rect, u_long* p) {
    if (!s_gpu_inited) Psyz_P4_GpuInit();
    if (!p || rect->w <= 0 || rect->h <= 0) return;

    flush_render_batch();
    clut_cache_flush_all();
    psyz_p4_tcache_invalidate_rect(rect->x, rect->y, rect->w, rect->h);

    int w = rect->w > VRAM_W ? VRAM_W : rect->w;
    int h = rect->h > VRAM_H ? VRAM_H : rect->h;
    if (hot_fb_overlaps_rect(rect->x, rect->y, w, h)) {
        Psyz_P4_FlushHotFbToVram();
        s_hot_valid = false;
    }

    const uint16_t* src = (const uint16_t*)p;
    if (!psyz_p4_dma2d_load_image(s_vram, rect->x, rect->y, w, h, src)) {
        for (int y = 0; y < h; y++) {
            uint16_t* dst =
                s_vram + ((rect->y + y) & (VRAM_H - 1)) * VRAM_W + rect->x;
            memcpy(dst, src, (size_t)w * sizeof(uint16_t));
            src += rect->w;
        }
        psyz_p4_tcache_sync_vram_rows(s_vram, rect->y, h);
    }
}

void Draw_StoreImage(RECT* rect, u_long* p) {
    if (!s_gpu_inited) Psyz_P4_GpuInit();
    if (!p || rect->w <= 0 || rect->h <= 0) return;

    flush_render_batch();
    if (hot_fb_overlaps_rect(rect->x, rect->y, rect->w, rect->h)) {
        Psyz_P4_FlushHotFbToVram();
    }

    int w = rect->w > VRAM_W ? VRAM_W : rect->w;
    int h = rect->h > VRAM_H ? VRAM_H : rect->h;
    uint16_t* dst = (uint16_t*)p;
    for (int y = 0; y < h; y++) {
        const uint16_t* src =
            s_vram + ((rect->y + y) & (VRAM_H - 1)) * VRAM_W + rect->x;
        memcpy(dst, src, (size_t)w * sizeof(uint16_t));
        dst += rect->w;
    }
}

void Draw_MoveImage(RECT* rect, unsigned int x, unsigned int y) {
    if (!s_gpu_inited) Psyz_P4_GpuInit();
    if (rect->w <= 0 || rect->h <= 0) return;

    flush_render_batch();
    clut_cache_flush_all();

    int dx = (int)x, dy = (int)y;
    int w = rect->w > VRAM_W ? VRAM_W : rect->w;
    int h = rect->h > VRAM_H ? VRAM_H : rect->h;
    int maxx = rect->x > dx ? rect->x : dx;
    int maxy = rect->y > dy ? rect->y : dy;
    if (w > VRAM_W - maxx) w = VRAM_W - maxx;
    if (h > VRAM_H - maxy) h = VRAM_H - maxy;
    if (w <= 0 || h <= 0 || rect->x < 0 || rect->y < 0 || dx < 0 || dy < 0) {
        return;
    }

    if (hot_fb_overlaps_rect(rect->x, rect->y, w, h) ||
        hot_fb_overlaps_rect(dx, dy, w, h)) {
        Psyz_P4_FlushHotFbToVram();
        s_hot_valid = false;
    }
    psyz_p4_tcache_invalidate_rect(dx, dy, w, h);

    if (!psyz_p4_dma2d_move_image(s_vram, rect->x, rect->y, dx, dy, w, h)) {
        if (dy <= rect->y) {
            for (int r = 0; r < h; r++) {
                memmove(s_vram + (size_t)(dy + r) * VRAM_W + dx,
                        s_vram + (size_t)(rect->y + r) * VRAM_W + rect->x,
                        (size_t)w * sizeof(uint16_t));
            }
        } else {
            for (int r = h - 1; r >= 0; r--) {
                memmove(s_vram + (size_t)(dy + r) * VRAM_W + dx,
                        s_vram + (size_t)(rect->y + r) * VRAM_W + rect->x,
                        (size_t)w * sizeof(uint16_t));
            }
        }
        psyz_p4_tcache_sync_vram_rows(s_vram, dy, h);
    }
}

int Draw_PushPrim(u_long* packets, int max_len) {
    if (!s_gpu_inited) Psyz_P4_GpuInit();

    int len = max_len;
    int code = (int)(*packets >> 24) & 0xFF;
    bool isPoly = !(code & 0x40);
    bool isLine = (code & 0x40) && !(code & 0x20);
    bool isTile = (code & 0x40) && (code & 0x20);
    bool isTextured = (code & TEXTURED) != 0;
    bool isGouraud = (code & GOURAUD) != 0;
    bool isShadeTex = !((code & 1) && isTextured && !isLine);
    bool isSemi = (code & SEMITRANSP) != 0;
    uint16_t tpage = 0, clut = 0;
    SV16 v[4];

    uint8_t r0 = 0x80, g0 = 0x80, b0 = 0x80;
    if (isShadeTex) {
        r0 = (uint8_t)(*packets >> 0);
        g0 = (uint8_t)(*packets >> 8);
        b0 = (uint8_t)(*packets >> 16);
    }
    packets++;
    len--;

    if (isPoly) {
        if (!(code & TRIANGLE)) {
            return max_len - len;
        }
        int n = (code & EXTRA_VERTEX) ? 4 : 3;
        for (int i = 0; i < n; i++) {
            v[i].r = r0;
            v[i].g = g0;
            v[i].b = b0;
            if (i > 0 && isGouraud && len > 0) {
                v[i].r = ((const uint8_t*)packets)[0];
                v[i].g = ((const uint8_t*)packets)[1];
                v[i].b = ((const uint8_t*)packets)[2];
                packets++;
                len--;
            }
            if (len <= 0) return max_len - len;
            v[i].x = s11(((const short*)packets)[0]);
            v[i].y = s11(((const short*)packets)[1]);
            packets++;
            len--;
            if (isTextured && len > 0) {
                v[i].u = ((const uint8_t*)packets)[0];
                v[i].v = ((const uint8_t*)packets)[1];
                if (i == 0) {
                    clut = ((const uint16_t*)packets)[1];
                } else if (i == 1) {
                    tpage = ((const uint16_t*)packets)[1];
                }
                packets++;
                len--;
            } else {
                v[i].u = v[i].v = 0;
            }
        }
        if (!isTextured) tpage = cur_tpage;
        if (!isShadeTex) {
            for (int i = 0; i < n; i++) {
                v[i].r = v[i].g = v[i].b = 0x80;
            }
        }
        record_tri(&v[0], &v[1], &v[2], isTextured, tpage, clut, isSemi,
                   isGouraud);
        if (n == 4) {
            record_tri(&v[1], &v[3], &v[2], isTextured, tpage, clut, isSemi,
                       isGouraud);
        }
    } else if (isLine) {
        bool padding = true;
        int nPoints = ((code >> 2) & 3) + 1;
        if (nPoints == 1) {
            padding = false;
            nPoints++;
        }
        SV16 pts[4];
        int parsed = 0;
        pts[0].r = r0; pts[0].g = g0; pts[0].b = b0;
        for (int i = 0; len > 0 && i < nPoints; i++) {
            pts[i].x = (int16_t)(s11(((const short*)packets)[0]) + st.ox);
            pts[i].y = (int16_t)(s11(((const short*)packets)[1]) + st.oy);
            packets++;
            len--;
            parsed = i + 1;
            if (len > 0 && i + 1 < nPoints && isGouraud) {
                pts[i + 1].r = ((const uint8_t*)packets)[0];
                pts[i + 1].g = ((const uint8_t*)packets)[1];
                pts[i + 1].b = ((const uint8_t*)packets)[2];
                packets++;
                len--;
            }
        }
        if (!isGouraud) {
            for (int i = 1; i < parsed; i++) {
                pts[i].r = pts[0].r;
                pts[i].g = pts[0].g;
                pts[i].b = pts[0].b;
            }
        }
        for (int i = 0; i + 1 < parsed; i++) {
            int ya = pts[i].y < pts[i + 1].y ? pts[i].y : pts[i + 1].y;
            int yb = pts[i].y > pts[i + 1].y ? pts[i].y : pts[i + 1].y;
            if (ya < st.y0) ya = st.y0;
            if (yb > st.y1) yb = st.y1;
            if (ya > yb) continue;
            if (s_cmd_count >= MAX_RENDER_CMDS) flush_render_batch();
            if (s_cmd_count == 0) {
                s_clip_x0 = st.x0; s_clip_y0 = st.y0;
                s_clip_x1 = st.x1; s_clip_y1 = st.y1;
            }
            RenderCmd* cmd = &s_cmds[s_cmd_count++];
            cmd->type = RCMD_LINE;
            cmd->v[0] = pts[i];
            cmd->v[1] = pts[i + 1];
            cmd->miny = (int16_t)ya;
            cmd->maxy = (int16_t)yb;
            cmd->flags = (uint8_t)(isSemi ? RFLAG_SEMI : 0);
            cmd->bpp_abr = (uint8_t)(((cur_tpage >> 5) & 3) << 2);
            cmd->page = NULL;
            cmd->clut_src = NULL;
        }
        if (padding && len > 0) {
            packets++;
            len--;
        }
    } else if (isTile) {
        int w = 0, h = 0;
        v[0].r = r0; v[0].g = g0; v[0].b = b0;
        v[0].x = s11(((const short*)packets)[0]);
        v[0].y = s11(((const short*)packets)[1]);
        packets++;
        len--;
        if (isTextured) {
            v[0].u = ((const uint8_t*)packets)[0];
            v[0].v = ((const uint8_t*)packets)[1];
            clut = ((const uint16_t*)packets)[1];
            tpage = cur_tpage;
            packets++;
            len--;
        }
        switch (code & ~3) {
        case 0x60:
        case 0x64:
            w = ((const int16_t*)packets)[0];
            h = ((const int16_t*)packets)[1];
            packets++;
            len--;
            break;
        case 0x68:
        case 0x6C:
            w = h = 1;
            break;
        case 0x70:
        case 0x74:
            w = h = 8;
            break;
        case 0x78:
        case 0x7C:
            w = h = 16;
            break;
        default:
            break;
        }
        if (w > 0 && h > 0) {
            int x0 = v[0].x + st.ox;
            int y0 = v[0].y + st.oy;
            int xa = x0 < st.x0 ? st.x0 : x0;
            int xb = x0 + w - 1 > st.x1 ? st.x1 : x0 + w - 1;
            int ya = y0 < st.y0 ? st.y0 : y0;
            int yb = y0 + h - 1 > st.y1 ? st.y1 : y0 + h - 1;
            if (xa <= xb && ya <= yb) {
                if (s_cmd_count >= MAX_RENDER_CMDS) flush_render_batch();
                if (s_cmd_count == 0) {
                    s_clip_x0 = st.x0; s_clip_y0 = st.y0;
                    s_clip_x1 = st.x1; s_clip_y1 = st.y1;
                }
                RenderCmd* cmd = &s_cmds[s_cmd_count++];
                cmd->miny = (int16_t)ya;
                cmd->maxy = (int16_t)yb;
                if (isTextured) {
                    cmd->type = RCMD_SPRITE;
                    cmd->v[0] = v[0];
                    cmd->v[0].x = (int16_t)x0;
                    cmd->v[0].y = (int16_t)y0;
                    cmd->v[1].x = (int16_t)w;
                    cmd->v[1].y = (int16_t)h;
                    cmd->flags = (uint8_t)(RFLAG_TEXTURED |
                                           (isSemi ? RFLAG_SEMI : 0));
                    int min_v = (v[0].v + (ya - y0)) & 0xFF;
                    int max_v = (v[0].v + (yb - y0)) & 0xFF;
                    if (max_v < min_v) { min_v = 0; max_v = 255; }
                    resolve_tex_for_cmd(cmd, tpage, clut, min_v, max_v);
                } else {
                    cmd->type = RCMD_TILE;
                    cmd->v[0] = v[0];
                    cmd->v[0].x = (int16_t)xa;
                    cmd->v[1].x = (int16_t)xb;
                    cmd->flags = (uint8_t)(isSemi ? RFLAG_SEMI : 0);
                    cmd->bpp_abr = (uint8_t)(((cur_tpage >> 5) & 3) << 2);
                    cmd->page = NULL;
                    cmd->clut_src = NULL;
                }
            }
        }
    }
    return max_len - len;
}

void Draw_DisplayEnable(unsigned int on) { display_enabled = (int)on; }
void Draw_DisplayArea(unsigned int x, unsigned int y) {
    display_area_px.x = (int)x;
    display_area_px.y = (int)y;
}
void Draw_DisplayHorizontalRange(unsigned int s, unsigned int e) {
    (void)s; (void)e;
}
void Draw_DisplayVerticalRange(unsigned int s, unsigned int e) {
    (void)s; (void)e;
}
void Draw_SetDisplayMode(DisplayMode* mode) {
    static const int hres[4] = {256, 320, 512, 640};
    display_size_px.x = mode->horizontal_resolution_368
                            ? 368
                            : hres[mode->horizontal_resolution];
    display_size_px.y = mode->vertical_resolution ? 480 : 240;
}
void Draw_PutDispEnv(DISPENV* disp) {
    display_area_px.x = disp->disp.x;
    display_area_px.y = disp->disp.y;
    if (disp->disp.w > 0) display_size_px.x = disp->disp.w;
    if (disp->disp.h > 0) display_size_px.y = disp->disp.h;
}

void Draw_Reset(void) {
    if (!s_gpu_inited) Psyz_P4_GpuInit();
    s_cmd_count = 0;
    st.x0 = 0; st.y0 = 0;
    st.x1 = VRAM_W - 1; st.y1 = VRAM_H - 1;
    st.ox = 0; st.oy = 0;
    cur_tpage = 0;
    s_hot_valid = false;
    s_hot_dirty = false;
    clut_cache_flush_all();
    psyz_p4_tcache_invalidate_all();
}

void Draw_ResetBuffer(void) { s_cmd_count = 0; }
void Draw_FlushBuffer(void) { flush_render_batch(); }
int Draw_ExequeSync(void) { return 0; }
