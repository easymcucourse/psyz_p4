/*
 * ESP32-P4 PIE (128-bit RISC-V SIMD + xesploop) hardware acceleration kernels
 * for PSY-Z (psyz_p4).
 *
 * All aligned functions require 16-byte aligned pointers and operate on blocks
 * of 8x 16-bit elements (16 bytes) per iteration.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 16-bit RGB5551 horizontal fill (8 pixels / iteration) */
void psyz_pie_fill_u16_aligned(uint16_t* dst, uint16_t color,
                               int count_blocks8);

/* PSX RGB5551 -> Display RGB565 scanout conversion (8 pixels / iteration) */
void psyz_pie_bgr555_to_rgb565_aligned(const uint16_t* src, uint16_t* dst,
                                       int count_blocks8);

/* PSX semi-transparent flat blend (abr = 0..3, 8 pixels / iteration) */
void psyz_pie_blend_flat_aligned(uint16_t* dst, int fr5, int fg5, int fb5,
                                 int abr, int count_blocks8);

/* Opaque Gouraud RGB5551 span with hardware zero-overhead loop (8 px / iter).
 * r_fx/g_fx/b_fx and rdx/gdx/bdx are 16.16 fixed-point [0..255.999].
 * Recommended for span lengths >= 32 pixels (count_blocks8 >= 4). */
void psyz_pie_gouraud_span_aligned(uint16_t* dst, int r_fx, int g_fx, int b_fx,
                                   int rdx, int gdx, int bdx,
                                   int count_blocks8);

/* SPU 16-bit signed saturating vector mix: dst[i] = sat16(dst[i] + src[i])
 * (8 samples / iteration, hardware zero-overhead loop). */
void psyz_pie_add_s16_sat_aligned(int16_t* dst, const int16_t* src,
                                  int count_blocks8);

#ifdef __cplusplus
}
#endif
