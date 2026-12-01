/* SPDX-License-Identifier: MPL-2.0
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */
/*
 * ESP32-P4 SPU backend for PSY-Z: forwards the register-level `Psyz_Spu*`
 * interface (psyz/spu.h) to p4-psx-hal's SPU.
 *
 * Replaces psyz/src/psyz/psyz_spu.c on ESP32-P4 builds (desktop builds keep
 * it).  Register offsets are the hardware's (0..1FFh from 1F801C00h), so
 * every call maps one to one; CD audio pulled from Psyz_CdPullSamples() is
 * fed into the HAL's CD input before each render.
 */
#include <psyz.h>
#include <psyz/cd.h>
#include <psyz/spu.h>
#include <string.h>

#include "esp_attr.h"
#include "p4hal.h"

#define SPU_REG_XFER_ADDR 0x1A6
#define SPU_REG_XFER_FIFO 0x1A8
#define RAM_MASK (PSYZ_SPU_RAM_SIZE - 1u)

/* Samples rendered since the last root-counter update (read by the port). */
volatile int psyz_pending_rcnt;

static int s_initialized;

void Psyz_SpuInit(void) {
    if (s_initialized) return;
    p4hal_spu_reset();
    s_initialized = 1;
}

void Psyz_SpuReset(int hot) {
    if (!hot) memset(p4hal_spu_ram(), 0, PSYZ_SPU_RAM_SIZE);
    p4hal_spu_reset(); /* keeps sound RAM */
    s_initialized = 1;
}

void Psyz_SpuWrite(unsigned int reg_offset, unsigned short value) {
    p4hal_spu_write(reg_offset, value);
}

unsigned short Psyz_SpuRead(unsigned int reg_offset) {
    return p4hal_spu_read(reg_offset);
}

/* The hardware transfer address is in 8-byte units (register 1A6h). */
void Psyz_SpuSetTransferAddr(unsigned int addr) {
    p4hal_spu_write(SPU_REG_XFER_ADDR, (uint16_t)((addr & RAM_MASK) >> 3));
}

unsigned int Psyz_SpuGetTransferAddr(void) {
    return ((unsigned int)p4hal_spu_read(SPU_REG_XFER_ADDR) << 3) & RAM_MASK;
}

void Psyz_SpuFifoWrite(unsigned short word) {
    p4hal_spu_write(SPU_REG_XFER_FIFO, word);
}

void Psyz_SpuFifoWriteBulk(const unsigned char* src, unsigned int size) {
    p4hal_spu_dma_write(src, size);
}

void Psyz_SpuMemRead(unsigned int offset, void* dst, unsigned int size) {
    const uint8_t* ram = p4hal_spu_ram();
    unsigned int start = offset & RAM_MASK;
    unsigned int head = PSYZ_SPU_RAM_SIZE - start;
    if (size <= head) {
        memcpy(dst, ram + start, size);
    } else {
        memcpy(dst, ram + start, head);
        memcpy((uint8_t*)dst + head, ram, size - head);
    }
}

void Psyz_SpuMemWrite(unsigned int offset, const void* src, unsigned int size) {
    uint8_t* ram = p4hal_spu_ram();
    unsigned int start = offset & RAM_MASK;
    unsigned int head = PSYZ_SPU_RAM_SIZE - start;
    if (size <= head) {
        memcpy(ram + start, src, size);
    } else {
        memcpy(ram + start, src, head);
        memcpy(ram, (const uint8_t*)src + head, size - head);
    }
}

unsigned char* Psyz_SpuGetRam(void) { return p4hal_spu_ram(); }

#define CD_PULL_FRAMES 512

void IRAM_ATTR Psyz_SpuPullSamples(short* out, int num_frames) {
    if (!s_initialized) {
        memset(out, 0, (size_t)num_frames * 2 * sizeof(short));
        return;
    }
    psyz_pending_rcnt += num_frames;

    /* Keep the HAL's CD input topped up from the PSY-Z CD layer. */
    static short cd[CD_PULL_FRAMES * 2];
    int want = num_frames * 2;
    while (want > 0 && p4hal_spu_cd_free_frames() >= CD_PULL_FRAMES) {
        size_t got = Psyz_CdPullSamples(cd, CD_PULL_FRAMES);
        if (got == 0) break;
        p4hal_spu_cd_push(cd, (int)got, PSYZ_SPU_SAMPLE_RATE);
        want -= (int)got;
    }

    p4hal_spu_render(out, num_frames);
}
