/*
 * ESP32-P4 2D-DMA M2M Engine & Internal HP SRAM Texture Band Cache for PSY-Z.
 *
 * Key hardware constraints respected here (verified on ESP32-P4 rev 1.3):
 *  - L2 Cache line size is 128 bytes. `esp_cache_msync(..., DIR_M2C)` strictly
 *    requires 128-byte aligned start address and length (never pass UNALIGNED).
 *  - On 1024-halfword (2048 B) stride VRAM, every full row is 2048 B = 16x 128 B
 *    cache lines, so row-granular cache syncs are naturally 128-byte aligned.
 *  - `LoadImage` / `MoveImage` fall back to CPU for tiny rectangles (< 1024 px)
 *    or overlapping `MoveImage` regions.
 */
#include "psyz_p4_dma2d.h"

#include <string.h>

#include "sdkconfig.h"

#if defined(CONFIG_IDF_TARGET_ESP32P4)

#include "esp_attr.h"
#include "esp_cache.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_private/dma2d.h"
#include "esp_timer.h"
#include "hal/cache_hal.h"
#include "hal/cache_ll.h"
#include "hal/color_types.h"
#include "hal/dma2d_ll.h"
#include "hal/dma2d_types.h"
#include "soc/dma2d_channel.h"

static const char* TAG = "psyz_dma2d";

#define VRAM_W_HW        1024
#define VRAM_H_ROWS      512
#define BAND_4BPP_W_HW   64
#define BAND_4BPP_H      64
#define BAND_4BPP_BYTES  (BAND_4BPP_W_HW * BAND_4BPP_H * sizeof(uint16_t)) /* 8 KiB */
#define BAND_8BPP_BYTES  (256 * BAND_4BPP_H)                               /* 16 KiB */
#define L2_LINE_BYTES    128u
#define ALIGN_DOWN(x, a) ((x) & ~((a) - 1u))
#define ALIGN_UP(x, a)   (((x) + ((a) - 1u)) & ~((a) - 1u))

#ifdef CONFIG_PSYZ_P4_TCACHE_SLOTS
#define TCACHE_MAX_SLOTS CONFIG_PSYZ_P4_TCACHE_SLOTS
#else
#define TCACHE_MAX_SLOTS 16
#endif

#ifdef CONFIG_PSYZ_P4_TCACHE_UNPACK_8BPP
#define TCACHE_UNPACK_8BPP 1
#else
#define TCACHE_UNPACK_8BPP 0
#endif

#ifndef CONFIG_PSYZ_P4_DMA2D_VRAM_OPS
#define PSYZ_DMA2D_VRAM_OPS 1
#else
#define PSYZ_DMA2D_VRAM_OPS CONFIG_PSYZ_P4_DMA2D_VRAM_OPS
#endif

#ifndef CONFIG_PSYZ_P4_DMA2D_TCACHE
#define PSYZ_DMA2D_TCACHE 1
#else
#define PSYZ_DMA2D_TCACHE CONFIG_PSYZ_P4_DMA2D_TCACHE
#endif

typedef struct {
    void* buf; /* u16[64][64] packed OR u8[64][256] unpacked */
    uint16_t key;
    uint32_t last_use;
} tcache_slot_t;

static bool s_inited;
static bool s_dma2d_ok;
static dma2d_pool_handle_t s_dma_pool;
static dma2d_trans_t* s_dma_trans;
static dma2d_descriptor_t* s_tx_desc;
static dma2d_descriptor_t* s_rx_desc;
static size_t s_desc_size;
static volatile int s_dma_done;

static tcache_slot_t s_slots[TCACHE_MAX_SLOTS];
static int s_num_slots;
static uint32_t s_use_clock;
static uint32_t s_pinned_mask;
#if TCACHE_UNPACK_8BPP
static uint16_t* s_unpack_stage; /* 8 KiB DMA bounce buffer for 4bpp->8bpp */
#endif

static uint32_t s_hits;
static uint32_t s_misses;
static uint32_t s_dma_us;

static inline bool addr_in_psram(const void* p) {
    uintptr_t a = (uintptr_t)p;
    return (a >= 0x48000000u && a < 0x4A000000u);
}

static void sync_c2m_aligned(const void* ptr, size_t len) {
    if (!ptr || len == 0) {
        return;
    }
    uintptr_t start = ALIGN_DOWN((uintptr_t)ptr, L2_LINE_BYTES);
    uintptr_t end = ALIGN_UP((uintptr_t)ptr + len, L2_LINE_BYTES);
    esp_cache_msync((void*)start, (size_t)(end - start),
                    ESP_CACHE_MSYNC_FLAG_DIR_C2M);
}

static void sync_m2c_aligned(void* ptr, size_t len) {
    if (!ptr || len == 0) {
        return;
    }
    uintptr_t start = ALIGN_DOWN((uintptr_t)ptr, L2_LINE_BYTES);
    uintptr_t end = ALIGN_UP((uintptr_t)ptr + len, L2_LINE_BYTES);
    esp_cache_msync((void*)start, (size_t)(end - start),
                    ESP_CACHE_MSYNC_FLAG_DIR_M2C);
}

static bool IRAM_ATTR on_dma2d_rx_eof(dma2d_channel_handle_t chan,
                                      dma2d_event_data_t* event_data,
                                      void* user_data) {
    (void)chan;
    (void)event_data;
    (void)user_data;
    __atomic_store_n(&s_dma_done, 1, __ATOMIC_RELEASE);
    return false;
}

static bool IRAM_ATTR on_dma2d_job_picked(
    uint32_t num_chans, const dma2d_trans_channel_info_t* chans,
    void* user_data) {
    (void)user_data;
    dma2d_channel_handle_t tx_chan = NULL;
    dma2d_channel_handle_t rx_chan = NULL;
    for (uint32_t i = 0; i < num_chans; i++) {
        if (chans[i].dir == DMA2D_CHANNEL_DIRECTION_TX) {
            tx_chan = chans[i].chan;
        } else if (chans[i].dir == DMA2D_CHANNEL_DIRECTION_RX) {
            rx_chan = chans[i].chan;
        }
    }

    dma2d_trigger_t trig = {
        .periph = DMA2D_TRIG_PERIPH_M2M,
        .periph_sel_id = SOC_DMA2D_TRIG_PERIPH_M2M_TX,
    };
    dma2d_connect(tx_chan, &trig);
    trig.periph_sel_id = SOC_DMA2D_TRIG_PERIPH_M2M_RX;
    dma2d_connect(rx_chan, &trig);

    dma2d_transfer_ability_t ability = {
        .data_burst_length = DMA2D_DATA_BURST_LENGTH_128,
        .desc_burst_en = true,
        .mb_size = DMA2D_MACRO_BLOCK_SIZE_NONE,
    };
    dma2d_set_transfer_ability(tx_chan, &ability);
    dma2d_set_transfer_ability(rx_chan, &ability);

    dma2d_rx_event_callbacks_t cbs = {
        .on_recv_eof = on_dma2d_rx_eof,
    };
    dma2d_register_rx_event_callbacks(rx_chan, &cbs, NULL);

    dma2d_set_desc_addr(tx_chan, (intptr_t)s_tx_desc);
    dma2d_set_desc_addr(rx_chan, (intptr_t)s_rx_desc);
    dma2d_start(tx_chan);
    dma2d_start(rx_chan);
    return false;
}

static bool IRAM_ATTR run_dma2d_transfer(const void* src, int src_w, int src_h,
                                         int sx, int sy, void* dst, int dst_w,
                                         int dst_h, int dx, int dy, int bw,
                                         int bh) {
    s_tx_desc->buffer = (void*)src;
    s_tx_desc->next = NULL;
    s_tx_desc->dma2d_en = 1;
    s_tx_desc->suc_eof = 1;
    s_tx_desc->err_eof = 0;
    s_tx_desc->ha_length = (uint32_t)src_w;
    s_tx_desc->va_size = (uint32_t)src_h;
    s_tx_desc->hb_length = (uint32_t)bw;
    s_tx_desc->vb_size = (uint32_t)bh;
    s_tx_desc->x = (uint32_t)sx;
    s_tx_desc->y = (uint32_t)sy;
    s_tx_desc->pbyte = DMA2D_DESCRIPTOR_PBYTE_2B0_PER_PIXEL;
    s_tx_desc->mode = DMA2D_DESCRIPTOR_BLOCK_RW_MODE_SINGLE;
    s_tx_desc->owner = DMA2D_DESCRIPTOR_BUFFER_OWNER_DMA;

    s_rx_desc->buffer = dst;
    s_rx_desc->next = NULL;
    s_rx_desc->dma2d_en = 1;
    s_rx_desc->suc_eof = 1;
    s_rx_desc->err_eof = 0;
    s_rx_desc->ha_length = (uint32_t)dst_w;
    s_rx_desc->va_size = (uint32_t)dst_h;
    s_rx_desc->hb_length = (uint32_t)bw;
    s_rx_desc->vb_size = (uint32_t)bh;
    s_rx_desc->x = (uint32_t)dx;
    s_rx_desc->y = (uint32_t)dy;
    s_rx_desc->pbyte = DMA2D_DESCRIPTOR_PBYTE_2B0_PER_PIXEL;
    s_rx_desc->mode = DMA2D_DESCRIPTOR_BLOCK_RW_MODE_SINGLE;
    s_rx_desc->owner = DMA2D_DESCRIPTOR_BUFFER_OWNER_DMA;

    esp_cache_msync(s_tx_desc, s_desc_size,
                    ESP_CACHE_MSYNC_FLAG_DIR_C2M |
                        ESP_CACHE_MSYNC_FLAG_INVALIDATE);
    esp_cache_msync(s_rx_desc, s_desc_size,
                    ESP_CACHE_MSYNC_FLAG_DIR_C2M |
                        ESP_CACHE_MSYNC_FLAG_INVALIDATE);

    static dma2d_trans_config_t conf = {
        .tx_channel_num = 1,
        .rx_channel_num = 1,
        .channel_flags = DMA2D_CHANNEL_FUNCTION_FLAG_SIBLING,
        .on_job_picked = on_dma2d_job_picked,
    };
    conf.user_config = NULL;

    __atomic_store_n(&s_dma_done, 0, __ATOMIC_RELEASE);
    if (dma2d_enqueue(s_dma_pool, &conf, s_dma_trans) != ESP_OK) {
        return false;
    }

    int64_t deadline = esp_timer_get_time() + 50000LL;
    while (!__atomic_load_n(&s_dma_done, __ATOMIC_ACQUIRE)) {
        if (esp_timer_get_time() >= deadline) {
            bool yield = false;
            dma2d_force_end(s_dma_trans, &yield);
            return false;
        }
    }
    return true;
}

void psyz_p4_dma2d_init(void) {
    if (s_inited) {
        return;
    }
    s_inited = true;

    uint32_t int_align =
        cache_hal_get_cache_line_size(CACHE_LL_LEVEL_INT_MEM, CACHE_TYPE_DATA);
    size_t align =
        int_align > DMA2D_LL_DESC_ALIGNMENT ? int_align : DMA2D_LL_DESC_ALIGNMENT;
    if (align < L2_LINE_BYTES) {
        align = L2_LINE_BYTES;
    }

    s_dma_trans = heap_caps_calloc(1, dma2d_get_trans_elm_size(),
                                   MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_desc_size = ALIGN_UP(sizeof(dma2d_descriptor_align8_t), align);
    s_tx_desc = heap_caps_aligned_calloc(
        align, 1, s_desc_size,
        MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT);
    s_rx_desc = heap_caps_aligned_calloc(
        align, 1, s_desc_size,
        MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT);

    if (s_dma_trans && s_tx_desc && s_rx_desc) {
        dma2d_pool_config_t pool_cfg = {
            .pool_id = 0,
            .intr_priority = 0,
        };
        if (dma2d_acquire_pool(&pool_cfg, &s_dma_pool) == ESP_OK) {
            s_dma2d_ok = true;
        }
    }

#if PSYZ_DMA2D_TCACHE
    size_t slot_bytes = TCACHE_UNPACK_8BPP ? BAND_8BPP_BYTES : BAND_4BPP_BYTES;
#if TCACHE_UNPACK_8BPP
    s_unpack_stage = heap_caps_aligned_calloc(
        align, 1, BAND_4BPP_BYTES,
        MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT);
#endif
    s_num_slots = 0;
    for (int i = 0; i < TCACHE_MAX_SLOTS; i++) {
        s_slots[i].key = 0xFFFF;
        s_slots[i].last_use = 0;
        /* Keep >= 112 KiB of internal HP SRAM free for task stacks and DMA */
        size_t free_int =
            heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (free_int < (112 * 1024 + slot_bytes)) {
            break;
        }
        s_slots[i].buf = heap_caps_aligned_calloc(
            align, 1, slot_bytes,
            MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT);
        if (!s_slots[i].buf) {
            break;
        }
        s_num_slots++;
    }
    ESP_LOGI(TAG, "2D-DMA=%d, tcache=%d slots x %u KiB (%s)",
             (int)s_dma2d_ok, s_num_slots, (unsigned)(slot_bytes / 1024),
             TCACHE_UNPACK_8BPP ? "8bpp-unpacked" : "4bpp-packed");
#else
    ESP_LOGI(TAG, "2D-DMA=%d, tcache=disabled", (int)s_dma2d_ok);
#endif
}

bool psyz_p4_dma2d_available(void) {
    if (!s_inited) {
        psyz_p4_dma2d_init();
    }
    return s_dma2d_ok;
}

bool psyz_p4_dma2d_copy_rect16(const uint16_t* src, int src_w, int src_h,
                               int sx, int sy, uint16_t* dst, int dst_w,
                               int dst_h, int dx, int dy, int bw, int bh,
                               bool src_in_psram, bool dst_in_psram) {
    if (!s_inited) {
        psyz_p4_dma2d_init();
    }
    if (!s_dma2d_ok || bw <= 0 || bh <= 0) {
        return false;
    }

    /* Flush CPU cache lines covering source rows before DMA reads them */
    if (src_in_psram) {
        sync_c2m_aligned(src + (size_t)sy * (size_t)src_w,
                         (size_t)bh * (size_t)src_w * sizeof(uint16_t));
    }
    /* If destination is in PSRAM and partial-row write may share L2 cache lines
     * with adjacent untouched pixels, write back destination first so M2C
     * invalidate afterwards never discards neighboring CPU writes. */
    if (dst_in_psram) {
        sync_c2m_aligned(dst + (size_t)dy * (size_t)dst_w,
                         (size_t)bh * (size_t)dst_w * sizeof(uint16_t));
    }

    if (!run_dma2d_transfer(src, src_w, src_h, sx, sy, dst, dst_w, dst_h, dx,
                            dy, bw, bh)) {
        return false;
    }

    /* Invalidate cache for DMA-written destination region */
    sync_m2c_aligned(dst + (size_t)dy * (size_t)dst_w,
                     (size_t)bh * (size_t)dst_w * sizeof(uint16_t));
    return true;
}

bool psyz_p4_dma2d_load_image(uint16_t* vram, int x, int y, int w, int h,
                              const uint16_t* src) {
#if !PSYZ_DMA2D_VRAM_OPS
    (void)vram; (void)x; (void)y; (void)w; (void)h; (void)src;
    return false;
#else
    if (!s_inited) {
        psyz_p4_dma2d_init();
    }
    /* Below 1024 pixels (~2 KiB), CPU memcpy beats DMA setup + cache sync */
    if (!s_dma2d_ok || !vram || !src || w * h < 1024) {
        return false;
    }
    if (x < 0 || y < 0 || x + w > VRAM_W_HW || y + h > VRAM_H_ROWS) {
        return false;
    }
    /* DMA2D requires DMA-capable memory (PSRAM or internal SRAM, not flash rodata) */
    uintptr_t sa = (uintptr_t)src;
    bool src_psram = addr_in_psram(src);
    bool src_sram = (sa >= 0x4FF00000u && sa < 0x4FFC0000u);
    if (!src_psram && !src_sram) {
        return false;
    }
    /* 16-bit alignment required for PBYTE_2B0_PER_PIXEL */
    if (sa & 1u) {
        return false;
    }
    return psyz_p4_dma2d_copy_rect16(src, w, h, 0, 0, vram, VRAM_W_HW,
                                     VRAM_H_ROWS, x, y, w, h, src_psram,
                                     addr_in_psram(vram));
#endif
}

bool psyz_p4_dma2d_move_image(uint16_t* vram, int sx, int sy, int dx, int dy,
                              int w, int h) {
#if !PSYZ_DMA2D_VRAM_OPS
    (void)vram; (void)sx; (void)sy; (void)dx; (void)dy; (void)w; (void)h;
    return false;
#else
    if (!s_inited) {
        psyz_p4_dma2d_init();
    }
    if (!s_dma2d_ok || !vram || w * h < 1024) {
        return false;
    }
    if (sx < 0 || sy < 0 || dx < 0 || dy < 0 || sx + w > VRAM_W_HW ||
        sy + h > VRAM_H_ROWS || dx + w > VRAM_W_HW || dy + h > VRAM_H_ROWS) {
        return false;
    }
    /* Overlapping regions must fall back to CPU memmove */
    if (sx < dx + w && sx + w > dx && sy < dy + h && sy + h > dy) {
        return false;
    }
    bool in_psram = addr_in_psram(vram);
    return psyz_p4_dma2d_copy_rect16(vram, VRAM_W_HW, VRAM_H_ROWS, sx, sy, vram,
                                     VRAM_W_HW, VRAM_H_ROWS, dx, dy, w, h,
                                     in_psram, in_psram);
#endif
}

bool psyz_p4_dma2d_sram_to_vram(const uint16_t* sram_fb, int fb_w, int fb_h,
                                uint16_t* vram, int dst_x, int dst_y) {
    if (!s_inited) {
        psyz_p4_dma2d_init();
    }
    if (!s_dma2d_ok || !sram_fb || !vram || fb_w <= 0 || fb_h <= 0) {
        return false;
    }
    if (dst_x < 0 || dst_y < 0 || dst_x + fb_w > VRAM_W_HW ||
        dst_y + fb_h > VRAM_H_ROWS) {
        return false;
    }
    /* SRAM hot-FB lives in internal HP SRAM (write-back L1/L2 sync before DMA) */
    sync_c2m_aligned(sram_fb, (size_t)fb_w * (size_t)fb_h * sizeof(uint16_t));
    if (addr_in_psram(vram)) {
        sync_c2m_aligned(vram + (size_t)dst_y * VRAM_W_HW,
                         (size_t)fb_h * VRAM_W_HW * sizeof(uint16_t));
    }
    if (!run_dma2d_transfer(sram_fb, fb_w, fb_h, 0, 0, vram, VRAM_W_HW,
                            VRAM_H_ROWS, dst_x, dst_y, fb_w, fb_h)) {
        return false;
    }
    if (addr_in_psram(vram)) {
        sync_m2c_aligned(vram + (size_t)dst_y * VRAM_W_HW,
                         (size_t)fb_h * VRAM_W_HW * sizeof(uint16_t));
    }
    return true;
}

bool psyz_p4_dma2d_vram_to_sram(const uint16_t* vram, int src_x, int src_y,
                                uint16_t* sram_fb, int fb_w, int fb_h) {
    if (!s_inited) {
        psyz_p4_dma2d_init();
    }
    if (!s_dma2d_ok || !sram_fb || !vram || fb_w <= 0 || fb_h <= 0) {
        return false;
    }
    if (src_x < 0 || src_y < 0 || src_x + fb_w > VRAM_W_HW ||
        src_y + fb_h > VRAM_H_ROWS) {
        return false;
    }
    if (addr_in_psram(vram)) {
        sync_c2m_aligned(vram + (size_t)src_y * VRAM_W_HW,
                         (size_t)fb_h * VRAM_W_HW * sizeof(uint16_t));
    }
    if (!run_dma2d_transfer(vram, VRAM_W_HW, VRAM_H_ROWS, src_x, src_y, sram_fb,
                            fb_w, fb_h, 0, 0, fb_w, fb_h)) {
        return false;
    }
    sync_m2c_aligned(sram_fb, (size_t)fb_w * (size_t)fb_h * sizeof(uint16_t));
    return true;
}

/* ---- 2D-DMA 4bpp texture band cache ------------------------------------ */

void psyz_p4_tcache_invalidate_all(void) {
    for (int i = 0; i < s_num_slots; i++) {
        s_slots[i].key = 0xFFFF;
    }
}

void psyz_p4_tcache_invalidate_rect(int x, int y, int w, int h) {
    if (w <= 0 || h <= 0) {
        return;
    }
    int rx0 = x, rx1 = x + w - 1;
    int ry0 = y, ry1 = y + h - 1;
    for (int i = 0; i < s_num_slots; i++) {
        uint16_t key = s_slots[i].key;
        if (key == 0xFFFF) {
            continue;
        }
        uint16_t tpage_id = key >> 2;
        int band = key & 3;
        int px0 = (tpage_id & 0xF) * 64;
        int px1 = px0 + BAND_4BPP_W_HW - 1;
        int py0 = ((tpage_id >> 4) & 1) * 256 + band * BAND_4BPP_H;
        int py1 = py0 + BAND_4BPP_H - 1;
        if (rx0 <= px1 && rx1 >= px0 && ry0 <= py1 && ry1 >= py0) {
            s_slots[i].key = 0xFFFF;
        }
    }
}

void psyz_p4_tcache_sync_vram_rows(uint16_t* vram, int y, int h) {
    if (!s_dma2d_ok || !vram || h <= 0) {
        return;
    }
    if (y < 0) {
        h += y;
        y = 0;
    }
    if (y + h > VRAM_H_ROWS) {
        h = VRAM_H_ROWS - y;
    }
    if (h <= 0) {
        return;
    }
    sync_c2m_aligned(vram + (size_t)y * VRAM_W_HW,
                     (size_t)h * VRAM_W_HW * sizeof(uint16_t));
}

#if TCACHE_UNPACK_8BPP
static void IRAM_ATTR unpack_4bpp_band_to_8bpp(const uint16_t* src_packed,
                                               uint8_t* dst_8bpp) {
    for (int i = 0; i < BAND_4BPP_W_HW * BAND_4BPP_H; i++) {
        uint16_t hw = src_packed[i];
        dst_8bpp[0] = (uint8_t)(hw & 0xFu);
        dst_8bpp[1] = (uint8_t)((hw >> 4) & 0xFu);
        dst_8bpp[2] = (uint8_t)((hw >> 8) & 0xFu);
        dst_8bpp[3] = (uint8_t)((hw >> 12) & 0xFu);
        dst_8bpp += 4;
    }
}
#endif

bool IRAM_ATTR psyz_p4_tcache_pin_4bpp_band(uint16_t* vram, uint16_t tpage_id,
                                            int band, PsyzP4TexBand* out_band) {
#if !PSYZ_DMA2D_TCACHE
    (void)vram; (void)tpage_id; (void)band; (void)out_band;
    return false;
#else
    if (!s_inited) {
        psyz_p4_dma2d_init();
    }
    if (s_num_slots <= 0 || !out_band) {
        return false;
    }

    uint16_t key = (uint16_t)(((tpage_id & 0x1F) << 2) | (band & 3));
    for (int i = 0; i < s_num_slots; i++) {
        if (s_slots[i].key == key) {
            s_slots[i].last_use = ++s_use_clock;
            if (i < 32) {
                s_pinned_mask |= (1u << i);
            }
            s_hits++;
            out_band->data = s_slots[i].buf;
            out_band->is_unpacked_8bpp = TCACHE_UNPACK_8BPP;
            return true;
        }
    }

    int victim = -1;
    uint32_t oldest = UINT32_MAX;
    for (int i = 0; i < s_num_slots; i++) {
        if (i < 32 && (s_pinned_mask & (1u << i))) {
            continue;
        }
        if (s_slots[i].key == 0xFFFF) {
            victim = i;
            break;
        }
        if (s_slots[i].last_use < oldest) {
            oldest = s_slots[i].last_use;
            victim = i;
        }
    }
    if (victim < 0) {
        return false;
    }

    int px = (tpage_id & 0xF) * 64;
    int py = ((tpage_id >> 4) & 1) * 256 + (band & 3) * BAND_4BPP_H;

    int64_t t0 = esp_timer_get_time();
#if TCACHE_UNPACK_8BPP
    uint16_t* dma_dst = s_unpack_stage;
#else
    uint16_t* dma_dst = (uint16_t*)s_slots[victim].buf;
#endif
    bool ok = false;
    if (s_dma2d_ok && dma_dst) {
        ok = run_dma2d_transfer(vram, VRAM_W_HW, VRAM_H_ROWS, px, py, dma_dst,
                                BAND_4BPP_W_HW, BAND_4BPP_H, 0, 0,
                                BAND_4BPP_W_HW, BAND_4BPP_H);
        if (ok) {
            sync_m2c_aligned(dma_dst, BAND_4BPP_BYTES);
        }
    }
    if (!ok && dma_dst) {
        const uint16_t* src = vram + (size_t)py * VRAM_W_HW + px;
        for (int y = 0; y < BAND_4BPP_H; y++) {
            memcpy(dma_dst + (size_t)y * BAND_4BPP_W_HW,
                   src + (size_t)y * VRAM_W_HW,
                   BAND_4BPP_W_HW * sizeof(uint16_t));
        }
    }
#if TCACHE_UNPACK_8BPP
    if (dma_dst) {
        unpack_4bpp_band_to_8bpp(dma_dst, (uint8_t*)s_slots[victim].buf);
    } else {
        /* Fallback direct unpack if stage buffer failed to allocate */
        const uint16_t* src = vram + (size_t)py * VRAM_W_HW + px;
        uint8_t* out8 = (uint8_t*)s_slots[victim].buf;
        for (int y = 0; y < BAND_4BPP_H; y++) {
            const uint16_t* row = src + (size_t)y * VRAM_W_HW;
            for (int x = 0; x < BAND_4BPP_W_HW; x++) {
                uint16_t hw = row[x];
                out8[0] = (uint8_t)(hw & 0xFu);
                out8[1] = (uint8_t)((hw >> 4) & 0xFu);
                out8[2] = (uint8_t)((hw >> 8) & 0xFu);
                out8[3] = (uint8_t)((hw >> 12) & 0xFu);
                out8 += 4;
            }
        }
    }
#endif
    s_dma_us += (uint32_t)(esp_timer_get_time() - t0);
    s_misses++;

    s_slots[victim].key = key;
    s_slots[victim].last_use = ++s_use_clock;
    if (victim < 32) {
        s_pinned_mask |= (1u << victim);
    }
    out_band->data = s_slots[victim].buf;
    out_band->is_unpacked_8bpp = TCACHE_UNPACK_8BPP;
    return true;
#endif
}

void psyz_p4_tcache_unpin_all(void) { s_pinned_mask = 0; }

void psyz_p4_tcache_get_stats(uint32_t* hits, uint32_t* misses,
                              uint32_t* dma_us) {
    if (hits) *hits = s_hits;
    if (misses) *misses = s_misses;
    if (dma_us) *dma_us = s_dma_us;
    s_hits = 0;
    s_misses = 0;
    s_dma_us = 0;
}

#else /* !CONFIG_IDF_TARGET_ESP32P4 */

void psyz_p4_dma2d_init(void) {}
bool psyz_p4_dma2d_available(void) { return false; }
bool psyz_p4_dma2d_copy_rect16(const uint16_t* src, int src_w, int src_h,
                               int sx, int sy, uint16_t* dst, int dst_w,
                               int dst_h, int dx, int dy, int bw, int bh,
                               bool src_in_psram, bool dst_in_psram) {
    (void)src; (void)src_w; (void)src_h; (void)sx; (void)sy;
    (void)dst; (void)dst_w; (void)dst_h; (void)dx; (void)dy;
    (void)bw; (void)bh; (void)src_in_psram; (void)dst_in_psram;
    return false;
}
bool psyz_p4_dma2d_load_image(uint16_t* vram, int x, int y, int w, int h,
                              const uint16_t* src) {
    (void)vram; (void)x; (void)y; (void)w; (void)h; (void)src;
    return false;
}
bool psyz_p4_dma2d_move_image(uint16_t* vram, int sx, int sy, int dx, int dy,
                              int w, int h) {
    (void)vram; (void)sx; (void)sy; (void)dx; (void)dy; (void)w; (void)h;
    return false;
}
bool psyz_p4_dma2d_sram_to_vram(const uint16_t* sram_fb, int fb_w, int fb_h,
                                uint16_t* vram, int dst_x, int dst_y) {
    (void)sram_fb; (void)fb_w; (void)fb_h; (void)vram; (void)dst_x; (void)dst_y;
    return false;
}
bool psyz_p4_dma2d_vram_to_sram(const uint16_t* vram, int src_x, int src_y,
                                uint16_t* sram_fb, int fb_w, int fb_h) {
    (void)vram; (void)src_x; (void)src_y; (void)sram_fb; (void)fb_w; (void)fb_h;
    return false;
}
void psyz_p4_tcache_invalidate_all(void) {}
void psyz_p4_tcache_invalidate_rect(int x, int y, int w, int h) {
    (void)x; (void)y; (void)w; (void)h;
}
void psyz_p4_tcache_sync_vram_rows(uint16_t* vram, int y, int h) {
    (void)vram; (void)y; (void)h;
}
bool psyz_p4_tcache_pin_4bpp_band(uint16_t* vram, uint16_t tpage_id, int band,
                                  PsyzP4TexBand* out_band) {
    (void)vram; (void)tpage_id; (void)band; (void)out_band;
    return false;
}
void psyz_p4_tcache_unpin_all(void) {}
void psyz_p4_tcache_get_stats(uint32_t* hits, uint32_t* misses,
                              uint32_t* dma_us) {
    if (hits) *hits = 0;
    if (misses) *misses = 0;
    if (dma_us) *dma_us = 0;
}

#endif
