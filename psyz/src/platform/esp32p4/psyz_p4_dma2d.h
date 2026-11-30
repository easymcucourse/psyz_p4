/*
 * ESP32-P4 2D-DMA engine for PSY-Z:
 *   1. Hardware 2D-DMA VRAM block operations (LoadImage, MoveImage,
 *      SRAM Hot-FB <-> PSRAM VRAM writeback/load) with 128-byte L2 cache sync.
 *   2. 2D-DMA 4bpp texture band cache in internal HP SRAM (packed 8 KiB or
 *      pre-unpacked 8bpp 16 KiB bands for single-`lbu` inner loops), with
 *      lock-free pin/unpin for dual-core parallel rasterization.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize shared ESP32-P4 2D-DMA pool and internal HP SRAM texture cache.
 * Safe to call multiple times. */
void psyz_p4_dma2d_init(void);

/* Returns true if hardware 2D-DMA M2M transfers are available. */
bool psyz_p4_dma2d_available(void);

/* Generic 16-bit 2D rectangle copy (handles PSRAM/SRAM cache sync).
 * src_w/dst_w are row strides in 16-bit pixels; bw/bh are copy dimensions.
 * Returns true if completed via 2D-DMA, false if caller should fall back. */
bool psyz_p4_dma2d_copy_rect16(const uint16_t* src, int src_w, int src_h,
                               int sx, int sy, uint16_t* dst, int dst_w,
                               int dst_h, int dx, int dy, int bw, int bh,
                               bool src_in_psram, bool dst_in_psram);

/* 2D-DMA accelerated LoadImage (contiguous src -> 1024-stride PSRAM VRAM).
 * Returns true if completed by 2D-DMA, false to fall back to CPU memcpy. */
bool psyz_p4_dma2d_load_image(uint16_t* vram, int x, int y, int w, int h,
                              const uint16_t* src);

/* 2D-DMA accelerated MoveImage (non-overlapping 1024-stride PSRAM VRAM rect).
 * Returns false on overlap or tiny rects so caller falls back to memmove. */
bool psyz_p4_dma2d_move_image(uint16_t* vram, int sx, int sy, int dx, int dy,
                              int w, int h);

/* Fast 2D-DMA writeback: contiguous internal SRAM Hot-FB (fb_w x fb_h) ->
 * 1024-stride PSRAM VRAM at (dst_x, dst_y). (~0.30 ms for 320x240 @ 504 MB/s) */
bool psyz_p4_dma2d_sram_to_vram(const uint16_t* sram_fb, int fb_w, int fb_h,
                                uint16_t* vram, int dst_x, int dst_y);

/* Fast 2D-DMA load: 1024-stride PSRAM VRAM at (src_x, src_y) ->
 * contiguous internal SRAM Hot-FB (fb_w x fb_h). */
bool psyz_p4_dma2d_vram_to_sram(const uint16_t* vram, int src_x, int src_y,
                                uint16_t* sram_fb, int fb_w, int fb_h);

/* ---- 2D-DMA 4bpp texture band cache ------------------------------------ */

typedef struct {
    const void* data;   /* Packed u16[64][64] (stride_shift=6) OR
                         * unpacked u8[64][256] (stride_shift=8, is_8bpp=1) */
    uint8_t is_unpacked_8bpp;
} PsyzP4TexBand;

void psyz_p4_tcache_invalidate_all(void);
void psyz_p4_tcache_invalidate_rect(int x, int y, int w, int h);
void psyz_p4_tcache_sync_vram_rows(uint16_t* vram, int y, int h);

/* Fetch & pin a 64-row 4bpp texture band (tpage_id = tpage & 0x1F, band=0..3)
 * into internal HP SRAM so Core 0 and Core 1 can sample lock-free.
 * Returns true if pinned in internal SRAM, false to fall back to PSRAM VRAM. */
bool psyz_p4_tcache_pin_4bpp_band(uint16_t* vram, uint16_t tpage_id, int band,
                                  PsyzP4TexBand* out_band);

void psyz_p4_tcache_unpin_all(void);
void psyz_p4_tcache_get_stats(uint32_t* hits, uint32_t* misses,
                              uint32_t* dma_us);

#ifdef __cplusplus
}
#endif
