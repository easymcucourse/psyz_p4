/*
 * ESP32-P4 PIE (128-bit RISC-V SIMD + xesploop) assembly kernels for PSY-Z.
 *
 * All kernels assume 16-byte aligned pointers and process 8x 16-bit elements
 * per iteration using 128-bit PIE vector registers q0..q7.
 *
 * Architectural notes for ESP32-P4 PIE (xesppie):
 *  - PIE 3-bit GPR fields accept x8..x15 (s0, s1, a0..a5).
 *  - Right-shifts use `esp.vmul.u16` with SAR and vxrm=0 (FLOOR/truncate).
 *  - `esp.vadd.s16` / `esp.vsadds.s16` saturate to signed [-32768, 32767].
 *  - `esp.vsadds.u16` / `esp.vssubs.u16` saturate to unsigned [0, 65535].
 */

    .section .dram1.psyz_pie_const,"aw",@progbits
    .balign 16
.Lpie_const:
    /* +0:  0x001F (R mask) */
    .hword 0x001F, 0x001F, 0x001F, 0x001F, 0x001F, 0x001F, 0x001F, 0x001F
    /* +16: 0x03E0 (G mask) */
    .hword 0x03E0, 0x03E0, 0x03E0, 0x03E0, 0x03E0, 0x03E0, 0x03E0, 0x03E0
    /* +32: 0x7C00 (B mask / top 5-bit channel mask for 8.7 Gouraud) */
    .hword 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00
    /* +48: 0x0800 (R mul = <<11 at SAR=0, G4 mul = <<5 at SAR=6) */
    .hword 0x0800, 0x0800, 0x0800, 0x0800, 0x0800, 0x0800, 0x0800, 0x0800
    /* +64: 0x0001 (unit mul for exact 16-bit logical right-shift via SAR) */
    .hword 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001, 0x0001
    /* +80: 0x7C1F (R|B mask for abr==0 50/50 dual-channel blend) */
    .hword 0x7C1F, 0x7C1F, 0x7C1F, 0x7C1F, 0x7C1F, 0x7C1F, 0x7C1F, 0x7C1F

    .section .iram1.psyz_pie_ops,"ax",@progbits
    .align 4

/* =========================================================================
 * void psyz_pie_fill_u16_aligned(uint16_t *dst, uint16_t color, int count_blocks8)
 *   a0 = dst (16-byte aligned)
 *   a1 = color (low 16 bits)
 *   a2 = count_blocks8 (number of 8-pixel / 16-byte blocks)
 * ========================================================================= */
    .global psyz_pie_fill_u16_aligned
    .type   psyz_pie_fill_u16_aligned, @function
psyz_pie_fill_u16_aligned:
    blez    a2, .Lfill_done
    addi    sp, sp, -16
    sh      a1, 0(sp)
    mv      a3, sp
    esp.vldbc.16.ip q0, a3, 0
    addi    sp, sp, 16
.Lfill_loop:
    esp.vst.128.ip  q0, a0, 16
    addi    a2, a2, -1
    bnez    a2, .Lfill_loop
.Lfill_done:
    ret
    .size   psyz_pie_fill_u16_aligned, .-psyz_pie_fill_u16_aligned

/* =========================================================================
 * void psyz_pie_bgr555_to_rgb565_aligned(const uint16_t *src, uint16_t *dst,
 *                                        int count_blocks8)
 *   a0 = src (16-byte aligned, PSX RGB5551: R[4:0], G[9:5], B[14:10], STP[15])
 *   a1 = dst (16-byte aligned, RGB565:    R[15:11], G[10:5], B[4:0])
 *   a2 = count_blocks8
 * ========================================================================= */
    .global psyz_pie_bgr555_to_rgb565_aligned
    .type   psyz_pie_bgr555_to_rgb565_aligned, @function
psyz_pie_bgr555_to_rgb565_aligned:
    blez    a2, .Lconv_done

    /* Save CFG and force vxrm=0 (FLOOR/truncate for unsigned right-shifts) */
    esp.movx.r.cfg  a3
    mv      t1, a3
    andi    t0, a3, -241            /* clear vxrm bits [7:4] (~0xF0) */
    mv      a3, t0
    esp.movx.w.cfg  a3

    la      a3, .Lpie_const
    esp.vld.128.ip  q4, a3, 16      /* q4 = 0x001F (R mask) */
    esp.vld.128.ip  q5, a3, 16      /* q5 = 0x03E0 (G mask) */
    esp.vld.128.ip  q6, a3, 16      /* q6 = 0x7C00 (B mask) */
    esp.vld.128.ip  q7, a3, 16      /* q7 = 0x0800 (R<<11 / G4<<5 mul) */
    esp.vld.128.ip  q3, a3, 0       /* q3 = 0x0001 (unit mul for >>SAR) */

    li      a3, 0                   /* SAR = 0  for R * 0x0800 */
    li      a4, 10                  /* SAR = 10 for B >> 10 and (G<<1) >> 10 */
    li      a5, 6                   /* SAR = 6  for (G4 * 0x0800) >> 6 */

.Lconv_loop:
    esp.vld.128.ip  q0, a0, 16

    /* R: ((q0 & 0x001F) * 0x0800) >> 0 -> q1[15:11] */
    esp.andq        q1, q0, q4
    esp.movx.w.sar  a3
    esp.vmul.u16    q1, q1, q7

    /* G[5:1]: (q0 & 0x03E0) * 2 -> q2[10:6] */
    esp.andq        q2, q0, q5
    esp.vadd.u16    q2, q2, q2
    esp.orq         q1, q1, q2

    /* SAR = 10: extract G4 = q2 >> 10, B = (q0 & 0x7C00) >> 10 */
    esp.movx.w.sar  a4
    esp.vmul.u16    q2, q2, q3
    esp.andq        q0, q0, q6
    esp.vmul.u16    q0, q0, q3
    esp.orq         q1, q1, q0

    /* G[0]: (G4 * 0x0800) >> 6 -> bit 5 */
    esp.movx.w.sar  a5
    esp.vmul.u16    q2, q2, q7
    esp.orq         q1, q1, q2

    esp.vst.128.ip  q1, a1, 16
    addi    a2, a2, -1
    bnez    a2, .Lconv_loop

    /* Restore CFG */
    mv      a3, t1
    esp.movx.w.cfg  a3
.Lconv_done:
    ret
    .size   psyz_pie_bgr555_to_rgb565_aligned, .-psyz_pie_bgr555_to_rgb565_aligned

/* =========================================================================
 * void psyz_pie_blend_flat_aligned(uint16_t *dst, int fr5, int fg5, int fb5,
 *                                  int abr, int count_blocks8)
 *   a0 = dst (16-byte aligned, PSX RGB5551)
 *   a1 = fr5 [0..31], a2 = fg5 [0..31], a3 = fb5 [0..31]
 *   a4 = abr (0: (B+F)/2, 1: sat(B+F), 2: sat(B-F), 3: sat(B+F/4))
 *   a5 = count_blocks8
 * ========================================================================= */
    .global psyz_pie_blend_flat_aligned
    .type   psyz_pie_blend_flat_aligned, @function
psyz_pie_blend_flat_aligned:
    blez    a5, .Lblend_done

    andi    a1, a1, 31
    andi    a2, a2, 31
    andi    a3, a3, 31

    beqz    a4, .Lblend_abr0_setup

    /* abr == 3: pre-divide foreground by 4 and share abr == 1 add path */
    li      t0, 3
    bne     a4, t0, .Lblend_addsub_setup
    srli    a1, a1, 2
    srli    a2, a2, 2
    srli    a3, a3, 2
    li      a4, 1

.Lblend_addsub_setup:
    slli    a2, a2, 5
    slli    a3, a3, 10

    la      t0, .Lpie_const
    mv      t1, a4
    mv      a4, t0
    esp.vld.128.ip  q4, a4, 16      /* q4 = 0x001F (R mask) */
    esp.vld.128.ip  q5, a4, 16      /* q5 = 0x03E0 (G mask) */
    esp.vld.128.ip  q6, a4, 0       /* q6 = 0x7C00 (B mask) */

    li      t0, 1
    beq     t1, t0, .Lblend_abr1_loop

    /* -------- abr == 2: clamp(B - F, 0, 31) -------- */
.Lblend_abr2_loop:
    esp.vld.128.ip  q0, a0, 0
    esp.andq        q1, q0, q4
    esp.vssubs.u16  q1, q1, a1
    esp.andq        q2, q0, q5
    esp.vssubs.u16  q2, q2, a2
    esp.orq         q1, q1, q2
    esp.andq        q3, q0, q6
    esp.vssubs.u16  q3, q3, a3
    esp.orq         q1, q1, q3
    esp.vst.128.ip  q1, a0, 16
    addi    a5, a5, -1
    bnez    a5, .Lblend_abr2_loop
    ret

    /* -------- abr == 1 / 3: clamp(B + F, 0, 31) ---- */
.Lblend_abr1_loop:
    esp.vld.128.ip  q0, a0, 0
    esp.andq        q1, q0, q4
    esp.vsadds.u16  q1, q1, a1
    esp.vmin.u16    q1, q1, q4
    esp.andq        q2, q0, q5
    esp.vsadds.u16  q2, q2, a2
    esp.vmin.u16    q2, q2, q5
    esp.orq         q1, q1, q2
    esp.andq        q3, q0, q6
    esp.vsadds.u16  q3, q3, a3
    esp.vmin.u16    q3, q3, q6
    esp.orq         q1, q1, q3
    esp.vst.128.ip  q1, a0, 16
    addi    a5, a5, -1
    bnez    a5, .Lblend_abr1_loop
    ret

    /* -------- abr == 0: (B + F) >> 1 --------------- */
.Lblend_abr0_setup:
    slli    t0, a3, 10
    or      a1, a1, t0
    slli    a2, a2, 5

    esp.movx.r.cfg  a3
    mv      t1, a3
    andi    t0, a3, -241
    mv      a3, t0
    esp.movx.w.cfg  a3

    la      a3, .Lpie_const
    addi    a3, a3, 16
    esp.vld.128.ip  q5, a3, 48      /* q5 = 0x03E0 */
    esp.vld.128.ip  q6, a3, 16      /* q6 = 0x0001 */
    esp.vld.128.ip  q4, a3, 0       /* q4 = 0x7C1F */

    li      a3, 1
    esp.movx.w.sar  a3              /* SAR = 1 */

.Lblend_abr0_loop:
    esp.vld.128.ip  q0, a0, 0

    esp.andq        q1, q0, q4
    esp.vsadds.u16  q1, q1, a1
    esp.vmul.u16    q1, q1, q6
    esp.andq        q1, q1, q4

    esp.andq        q2, q0, q5
    esp.vsadds.u16  q2, q2, a2
    esp.vmul.u16    q2, q2, q6
    esp.andq        q2, q2, q5

    esp.orq         q1, q1, q2
    esp.vst.128.ip  q1, a0, 16
    addi    a5, a5, -1
    bnez    a5, .Lblend_abr0_loop

    mv      a3, t1
    esp.movx.w.cfg  a3
.Lblend_done:
    ret
    .size   psyz_pie_blend_flat_aligned, .-psyz_pie_blend_flat_aligned

/* =========================================================================
 * void psyz_pie_gouraud_span_aligned(uint16_t *dst, int r_fx, int g_fx,
 *                                    int b_fx, int rdx, int gdx, int bdx,
 *                                    int count_blocks8)
 *   a0 = dst (16-byte aligned, PSX RGB5551)
 *   a1 = r_fx (16.16), a2 = g_fx, a3 = b_fx
 *   a4 = rdx  (16.16), a5 = gdx,  a6 = bdx
 *   a7 = count_blocks8
 *
 * Uses signed 8.7 fixed-point (fx >> 9) in 16-bit vector lanes:
 *   bits [14:10] hold the exact 5-bit channel value [0..31], so:
 *     B5<<10 =  q_b & 0x7C00         (0 shifts)
 *     G5<<5  = (q_g & 0x7C00) >> 5   (SAR=5)
 *     R5<<0  = (q_r & 0x7C00) >> 10  (SAR=10)
 * ========================================================================= */
    .global psyz_pie_gouraud_span_aligned
    .type   psyz_pie_gouraud_span_aligned, @function
psyz_pie_gouraud_span_aligned:
    blez    a7, .Lgouraud_ret

    addi    sp, sp, -64
    sw      s0, 48(sp)
    sw      s1, 52(sp)

    /* Build initial 8-lane vectors (r_s16, g_s16, b_s16) at sp+0, +16, +32.
     * Clamp upper bound to 0x7FFF so slight >255.99 gradient overshoot never
     * wraps into negative signed 16-bit. */
    mv      t0, sp
    li      t1, 8
    mv      t2, a1                  /* cur_r */
    mv      t3, a2                  /* cur_g */
    mv      t4, a3                  /* cur_b */
    li      t6, 0x7FFF
.Lgouraud_init_loop:
    srai    t5, t2, 9
    ble     t5, t6, 1f
    mv      t5, t6
1:  sh      t5, 0(t0)
    srai    t5, t3, 9
    ble     t5, t6, 2f
    mv      t5, t6
2:  sh      t5, 16(t0)
    srai    t5, t4, 9
    ble     t5, t6, 3f
    mv      t5, t6
3:  sh      t5, 32(t0)
    add     t2, t2, a4
    add     t3, t3, a5
    add     t4, t4, a6
    addi    t0, t0, 2
    addi    t1, t1, -1
    bnez    t1, .Lgouraud_init_loop

    /* Load q0=r, q1=g, q2=b */
    mv      s0, sp
    esp.vld.128.ip  q0, s0, 16
    esp.vld.128.ip  q1, s0, 16
    esp.vld.128.ip  q2, s0, 0

    /* Compute 8-pixel signed 16-bit deltas: (dx * 8) >> 9 = dx >> 6 */
    srai    a1, a4, 6               /* a1 = dr8 */
    srai    a2, a5, 6               /* a2 = dg8 */
    srai    a3, a6, 6               /* a3 = db8 */

    /* Save CFG and force vxrm=0 */
    esp.movx.r.cfg  s0
    mv      s1, s0
    andi    t0, s0, -241
    mv      s0, t0
    esp.movx.w.cfg  s0

    /* Load constants: q3 = 0x7C00, q4 = 0x0001, q5 = 0 */
    la      s0, .Lpie_const
    addi    s0, s0, 32
    esp.vld.128.ip  q3, s0, 32      /* q3 = 0x7C00 (+32); s0 -> +64 */
    esp.vld.128.ip  q4, s0, 0       /* q4 = 0x0001 (+64) */
    esp.zero.q      q5              /* q5 = 0 */

    li      a4, 5                   /* SAR = 5 for G */
    li      a5, 10                  /* SAR = 10 for R */
    mv      s0, a7                  /* loop count */

    esp.lp.setup    0, s0, .Lgouraud_end
    /* B: clamp >= 0, mask bits [14:10] */
    esp.vmax.s16    q6, q2, q5
    esp.andq        q6, q6, q3

    /* G: clamp >= 0, mask [14:10], >> 5 into [9:5] */
    esp.vmax.s16    q7, q1, q5
    esp.andq        q7, q7, q3
    esp.movx.w.sar  a4
    esp.vmul.u16    q7, q7, q4
    esp.orq         q6, q6, q7

    /* R: clamp >= 0, mask [14:10], >> 10 into [4:0] */
    esp.vmax.s16    q7, q0, q5
    esp.andq        q7, q7, q3
    esp.movx.w.sar  a5
    esp.vmul.u16    q7, q7, q4
    esp.orq         q6, q6, q7

    /* Step 8 pixels with signed saturating 16-bit add */
    esp.vsadds.s16  q0, q0, a1
    esp.vsadds.s16  q1, q1, a2
    esp.vsadds.s16  q2, q2, a3
.Lgouraud_end:
    esp.vst.128.ip  q6, a0, 16

    /* Restore CFG and saved registers */
    mv      s0, s1
    esp.movx.w.cfg  s0
    lw      s0, 48(sp)
    lw      s1, 52(sp)
    addi    sp, sp, 64
.Lgouraud_ret:
    ret
    .size   psyz_pie_gouraud_span_aligned, .-psyz_pie_gouraud_span_aligned

/* =========================================================================
 * void psyz_pie_add_s16_sat_aligned(int16_t *dst, const int16_t *src,
 *                                   int count_blocks8)
 *   a0 = dst (16-byte aligned)
 *   a1 = src (16-byte aligned)
 *   a2 = count_blocks8 (number of 8-sample blocks)
 * ========================================================================= */
    .global psyz_pie_add_s16_sat_aligned
    .type   psyz_pie_add_s16_sat_aligned, @function
psyz_pie_add_s16_sat_aligned:
    blez    a2, .Lspu_add_done
.Lspu_add_loop:
    esp.vld.128.ip  q0, a0, 0
    esp.vld.128.ip  q1, a1, 16
    esp.vadd.s16    q0, q0, q1
    esp.vst.128.ip  q0, a0, 16
    addi    a2, a2, -1
    bnez    a2, .Lspu_add_loop
.Lspu_add_done:
    ret
    .size   psyz_pie_add_s16_sat_aligned, .-psyz_pie_add_s16_sat_aligned
