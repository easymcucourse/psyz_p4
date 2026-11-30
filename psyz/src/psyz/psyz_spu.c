#include <psyz.h>
#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#include "esp_attr.h"
#define PSYZ_ESP_XRAM EXT_RAM_BSS_ATTR
#define PSYZ_SPU_DRAM DRAM_ATTR
#define PSYZ_SPU_IRAM IRAM_ATTR
#else
#define PSYZ_ESP_XRAM
#define PSYZ_SPU_DRAM
#define PSYZ_SPU_IRAM
#endif

#ifndef PSYZ_P4_SPU_PIE_MIX
#if defined(CONFIG_IDF_TARGET_ESP32P4) && defined(CONFIG_PSYZ_P4_SPU_PIE_MIX)
#define PSYZ_P4_SPU_PIE_MIX 1
#else
#define PSYZ_P4_SPU_PIE_MIX 0
#endif
#endif

#if PSYZ_P4_SPU_PIE_MIX
extern void psyz_pie_add_s16_sat_aligned(
    int16_t* dst, const int16_t* src, int count_blocks8);
#endif

#include <psyz/log.h>
#include <assert.h>
#include <string.h>
#include "../../decomp/src/libspu/libspu_private.h"
#include "spu_gauss.h"

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(SPU_RXX) == 0x200, "SPU_RXX must be 0x200 bytes");
_Static_assert(
    sizeof(union SpuUnion) == sizeof(SPU_RXX), "SpuUnion must alias SPU_RXX");
#endif

// One ADPCM block decodes to 28 samples
#define ADPCM_BLOCK_BYTES 16
#define ADPCM_BLOCK_SAMPLES 28

static inline short clamp16(int v) {
    if (v < -32768)
        return -32768;
    if (v > 32767)
        return 32767;
    return v;
}

static inline short clamp15(int v) {
    if (v < -16384)
        return -16384;
    if (v > 16383)
        return 16383;
    return v;
}

static inline int sign4(int n) { return (n & 0x8) ? (n - 0x10) : n; }

// Decode one 16-byte SPU ADPCM block into 28 short samples. PS1 SPU ADPCM:
//   block[0]    = shift_filter: low nibble = shift (12-shift_in, or 9 if >12)
//                               high nibble = filter index (clamped 0..4)
//   block[1]    = flags: bit0 = loop-end, bit1 = repeat, bit2 = loop-start
//   block[2..15]= 14 bytes of 4-bit nibbles (low nibble first)
static PSYZ_SPU_IRAM void spu_adpcm_decode_block(
    const unsigned char block[ADPCM_BLOCK_BYTES], short* hist1, short* hist2,
    short out[ADPCM_BLOCK_SAMPLES], u8* flags_out) {
    static const int pos[5] = {0, 60, 115, 98, 122};
    static const int neg[5] = {0, 0, -52, -55, -60};

    int shift_in = block[0] & 0x0F;
    int shift = (shift_in > 12) ? 9 : (12 - shift_in);
    int filter = (block[0] >> 4) & 0x07;
    if (filter > 4)
        filter = 4;
    int f0 = pos[filter];
    int f1 = neg[filter];
    if (flags_out)
        *flags_out = block[1];

    short prev = *hist1;
    short prev2 = *hist2;
    for (int i = 0; i < 14; i++) {
        unsigned short byte = block[2 + i];
        for (int n = 0; n < 2; n++) {
            int t = sign4((byte >> (n * 4)) & 0x0F);
            int s = (t << shift) + ((prev * f0) >> 6) + ((prev2 * f1) >> 6);
            short final = clamp16(s);
            out[i * 2 + n] = final;
            prev2 = prev;
            prev = final;
        }
    }
    *hist1 = prev;
    *hist2 = prev2;
}

#define N_CHANNELS 2                      // stereo interleaved
#define CD_RING_FRAMES 4096               // must be power of 2
#define CD_RING_MASK (CD_RING_FRAMES - 1) // ring wrapper
#define CD_RING_LOW_WATER 1024            // refill when short of N frames
#define ENV_KEYON_DELAY_TICKS 6 // latency to simulate PS1 SPU latching a key-on

typedef enum {
    ADSR_ATTACK = 0,
    ADSR_DECAY,
    ADSR_SUSTAIN,
    ADSR_RELEASE,
    ADSR_OFF,
} AdsrState;

typedef struct {
    unsigned cur_addr;    // current 16-byte block address in SPU RAM
    unsigned repeat_addr; // from voice loop_addr reg, or block flag bit 2
    short hist1, hist2;
    short samples[ADPCM_BLOCK_SAMPLES];
    u8 block_flags; // flags byte of the most-recently-decoded block
    u8 sample_idx;  // next sample to consume from samples[] (0..28)
    unsigned spos;  // 16.16 fixed-point counter (1.0 = 0x10000)
    unsigned sinc;  // pitch_reg << 4 is the per-output-tick increment
    short gwin[4];  // GAUSS interpolation window
    u8 gpos;        // index to next decoded sample in gwin
    u8 active;
    u8 needs_decode;
    int env_vol;          // mirrors SPU_VOICE_REG::volumex
    unsigned env_counter; // rate divider, increases by 1 for all voice duration
    AdsrState env_state;  // voice phase, works like a state machine
    u8 key_off;           // set by key-off; drives the release phase
    u8 delay_ticks;       // key-on -> envelope-start pipeline latency
    u16 adsr_lo;          // mirrors SPU_VOICE_REG::adsr[0]
    u16 adsr_hi;          // mirrors SPU_VOICE_REG::adsr[1]
} VoiceState;

// Hot per-voice state (~2.4 KB) kept in internal DRAM on ESP32 to avoid PSRAM
// traffic during 24-voice @ 44.1 kHz synthesis.
PSYZ_SPU_DRAM static VoiceState spu_voices[PSYZ_SPU_NUM_VOICES];

// Bulk SPU state (512 KB SPU RAM + 16 KB CD ring) placed in external PSRAM.
PSYZ_ESP_XRAM static struct {
    u8 ram[PSYZ_SPU_RAM_SIZE];

    // Transfer address (byte address into SPU RAM)
    unsigned transfer_addr;

    // Capture buffer position
    u16 capture_pos;

    // CD audio ring buffer, refilled by Psyz_CdPullSamples
    short cd_ring[CD_RING_FRAMES * N_CHANNELS];
    unsigned cd_ring_read;
    unsigned cd_ring_count; // number of valid frames in ring

    u8 initialized;
} spu;

u8* Psyz_SpuGetRam(void) { return spu.ram; }

void Psyz_SpuInit(void) {
    if (spu.initialized)
        return;
    memset(&spu, 0, sizeof(spu));
    memset(spu_voices, 0, sizeof(spu_voices));
    spu.initialized = 1;
    INFOF("SPU emulation initialized");
}

static void spu_reset(void) {
    _spu_RXX->rxx.spustat = 0;
    for (int v = 0; v < PSYZ_SPU_NUM_VOICES; v++) {
        _spu_RXX->rxx.voice[v].volumex = 0;
    }
    memset(&spu, 0, sizeof(spu));
    memset(spu_voices, 0, sizeof(spu_voices));
}

static void spu_reset_hot(void) {
    /* 512KB on the stack is instantly fatal on an embedded task (ESP32-S3
       stacks are tens of KB), and needlessly deep on desktop threads too.
       Static: this path is not reentrant - it swaps SPU RAM around a reset. */
    PSYZ_ESP_XRAM static u8 saved_ram[PSYZ_SPU_RAM_SIZE];
    memcpy(saved_ram, spu.ram, PSYZ_SPU_RAM_SIZE);
    spu_reset();
    memcpy(spu.ram, saved_ram, PSYZ_SPU_RAM_SIZE);
}

void Psyz_SpuReset(int hot) {
    if (hot) {
        spu_reset_hot();
    } else {
        spu_reset();
    }
    spu.initialized = 1;
}

void Psyz_SpuSetTransferAddr(unsigned int addr) {
    spu.transfer_addr = addr & (PSYZ_SPU_RAM_SIZE - 1);
}

unsigned int Psyz_SpuGetTransferAddr(void) { return spu.transfer_addr; }

void Psyz_SpuFifoWrite(unsigned short word) {
#ifdef PLATFORM_LE
    *(unsigned short*)&spu.ram[spu.transfer_addr] = word;
#else
    spu.ram[spu.transfer_addr] = (unsigned char)(word & 0xFF);
    spu.ram[spu.transfer_addr + 1] = (unsigned char)((word >> 8) & 0xFF);
#endif
    spu.transfer_addr = (spu.transfer_addr + 2) & (PSYZ_SPU_RAM_SIZE - 1);
}

void Psyz_SpuFifoWriteBulk(const unsigned char* src, unsigned int size) {
    Psyz_SpuMemWrite(spu.transfer_addr, src, size);
    spu.transfer_addr = (spu.transfer_addr + size) & (PSYZ_SPU_RAM_SIZE - 1);
}

void Psyz_SpuMemRead(unsigned int offset, void* dst, unsigned int size) {
    unsigned int start = offset & (PSYZ_SPU_RAM_SIZE - 1);
    unsigned int head = PSYZ_SPU_RAM_SIZE - start;
    if (size <= head) {
        memcpy(dst, &spu.ram[start], size);
    } else {
        memcpy(dst, &spu.ram[start], head);
        memcpy((unsigned char*)dst + head, &spu.ram[0], size - head);
    }
}

void Psyz_SpuMemWrite(unsigned int offset, const void* src, unsigned int size) {
#ifdef ESP_PLATFORM
    Psyz_AudioLock();
#endif
    unsigned int start = offset & (PSYZ_SPU_RAM_SIZE - 1);
    unsigned int head = PSYZ_SPU_RAM_SIZE - start;
    if (size <= head) {
        memcpy(&spu.ram[start], src, size);
    } else {
        memcpy(&spu.ram[start], src, head);
        memcpy(&spu.ram[0], (const unsigned char*)src + head, size - head);
    }
#ifdef ESP_PLATFORM
    Psyz_AudioUnlock();
#endif
}

static void spu_key_on_voice(int v) {
    volatile SPU_RXX* rxx = &_spu_RXX->rxx;
    VoiceState* vs = &spu_voices[v];
    vs->cur_addr =
        ((unsigned)rxx->voice[v].addr << 3) & (PSYZ_SPU_RAM_SIZE - 1);
    vs->repeat_addr =
        ((unsigned)rxx->voice[v].loop_addr << 3) & (PSYZ_SPU_RAM_SIZE - 1);
    vs->hist1 = vs->hist2 = 0;
    vs->sample_idx = ADPCM_BLOCK_SAMPLES; // force decode on first consume
    vs->block_flags = 0;
    vs->needs_decode = 1;
    // sinc = pitch << 4; pitch=0x1000 -> sinc=0x10000 (1.0 in 16.16)
    unsigned pitch = rxx->voice[v].pitch;
    vs->sinc = (pitch & 0x3FFF) << 4;
    if (vs->sinc == 0)
        vs->sinc = 1;

    // Start spos at 1.0 so the first voice_step consumes exactly one sample.
    // The gauss window stays mostly zero-padded for several ticks, producing
    // the silent warmup-then-ringing pattern observed in PS1 captures
    vs->spos = 0x10000;

    // We do not reset vs->gpos at key-on for accuracy. On real PS1 hardware,
    // a voice on will carry the residual state from prior voice activity
    vs->active = 1;

    // reset the envelope to a fresh attack from zero
    vs->adsr_lo = rxx->voice[v].adsr[0];
    vs->adsr_hi = rxx->voice[v].adsr[1];
    vs->env_vol = 0;
    vs->env_counter = 0;
    vs->env_state = ADSR_ATTACK;
    vs->key_off = 0;
    vs->delay_ticks = ENV_KEYON_DELAY_TICKS;
    rxx->voice[v].volumex = 0;
}

void Psyz_SpuWrite(unsigned int reg_offset, unsigned short value) {
    if (reg_offset >= sizeof(SPU_RXX) || (reg_offset & 1)) {
        WARNF("Psyz_SpuWrite: bad offset 0x%X", reg_offset);
        return;
    }
    if (reg_offset == offsetof(SPU_RXX, spustat)) { // read-only
        return;
    }
#ifdef ESP_PLATFORM
    Psyz_AudioLock();
#endif
    _spu_RXX->raw[reg_offset >> 1] = value;
    // MSVC's C-mode offsetof is not an integer constant expression, so it
    // cannot appear in a case label. Use an if-chain instead.
    if (reg_offset == offsetof(SPU_RXX, key_on[0])) { // voices 0..15
        for (int v = 0; v < 16; v++) {
            if (value & (1u << v))
                spu_key_on_voice(v);
        }
    } else if (reg_offset == offsetof(SPU_RXX, key_on[1])) { // voices 16..23
        for (int v = 0; v < 8; v++) {
            if (value & (1u << v))
                spu_key_on_voice(16 + v);
        }
    } else if (reg_offset == offsetof(SPU_RXX, key_off[0])) { // voices 0..15
        for (int v = 0; v < 16; v++) {
            if (value & (1u << v))
                spu_voices[v].key_off = 1;
        }
    } else if (reg_offset == offsetof(SPU_RXX, key_off[1])) { // voices 16..23
        for (int v = 0; v < 8; v++) {
            if (value & (1u << v))
                spu_voices[16 + v].key_off = 1;
        }
    } else if (reg_offset == offsetof(SPU_RXX, trans_addr)) {
        Psyz_SpuSetTransferAddr((unsigned)value << 3);
    } else if (reg_offset == offsetof(SPU_RXX, trans_fifo)) {
        Psyz_SpuFifoWrite(value);
    }
#ifdef ESP_PLATFORM
    Psyz_AudioUnlock();
#endif
}

unsigned short Psyz_SpuRead(unsigned int reg_offset) {
    if (reg_offset >= sizeof(SPU_RXX) || (reg_offset & 1)) {
        WARNF("Psyz_SpuRead: bad offset 0x%X", reg_offset);
        return 0;
    }
    // offsetof is not an ICE under MSVC C mode, so it cannot be a case label.
    if (reg_offset == offsetof(SPU_RXX, trans_addr)) {
        return (unsigned short)((spu.transfer_addr >> 3) & 0xFFFF);
    }
    if (reg_offset == offsetof(SPU_RXX, spustat)) {
        // lower 6 bits mirror SPUCNT's low bits
        // bit 11, capture-buffer half-pointer, flipped by spu_tick.
        return (_spu_RXX->rxx.spucnt & 0x3F) |
               (_spu_RXX->rxx.spustat & (1u << 11));
    }
    return _spu_RXX->raw[reg_offset >> 1];
}

static void write_capture(unsigned int idx, short val) {
    unsigned int addr = (idx * 0x400) | spu.capture_pos;
    if (addr < PSYZ_SPU_RAM_SIZE) {
        *(short*)&spu.ram[addr] = val;
    }
}

static PSYZ_SPU_IRAM int voice_decode_one_sample(VoiceState* vs) {
    if (vs->sample_idx >= ADPCM_BLOCK_SAMPLES) {
        // end of block, and handle loop/end flags
        if (!vs->needs_decode && (vs->block_flags & 0x01)) {
            if (!(vs->block_flags & 0x02)) {
                vs->active = 0;
                vs->gwin[vs->gpos] = 0;
                vs->gpos = (vs->gpos + 1) & 3;
                return 0;
            }
            vs->cur_addr = vs->repeat_addr;
        }
        vs->needs_decode = 1;
        vs->sample_idx = 0;
    }
    if (vs->needs_decode) {
        unsigned int start = vs->cur_addr & (PSYZ_SPU_RAM_SIZE - 1);
        if (start <= PSYZ_SPU_RAM_SIZE - ADPCM_BLOCK_BYTES) {
            spu_adpcm_decode_block(
                &spu.ram[start], &vs->hist1, &vs->hist2, vs->samples,
                &vs->block_flags);
        } else {
            unsigned char block[ADPCM_BLOCK_BYTES];
            Psyz_SpuMemRead(start, block, ADPCM_BLOCK_BYTES);
            spu_adpcm_decode_block(
                block, &vs->hist1, &vs->hist2, vs->samples, &vs->block_flags);
        }
        if (vs->block_flags & 0x04) {
            vs->repeat_addr = vs->cur_addr;
        }
        vs->cur_addr =
            (vs->cur_addr + ADPCM_BLOCK_BYTES) & (PSYZ_SPU_RAM_SIZE - 1);
        vs->needs_decode = 0;
    }
    short s = vs->samples[vs->sample_idx++];
    vs->gwin[vs->gpos] = s;
    vs->gpos = (vs->gpos + 1) & 3;
    return 1;
}

static inline unsigned adsr_denominator(int rate) {
    return rate < 48 ? 1u : (1u << ((rate >> 2) - 11));
}

static inline int adsr_num_increase(int rate) {
    return rate < 48 ? (7 - (rate & 3)) << (11 - (rate >> 2))
                     : (7 - (rate & 3));
}

static inline int adsr_num_decrease(int rate) {
    return rate < 48 ? (-8 + (rate & 3)) << (11 - (rate >> 2))
                     : (-8 + (rate & 3));
}

// process voice ADSR envelope by one sample, calculate ADSR envelope volume
static PSYZ_SPU_IRAM void voice_envelope_step(VoiceState* vs) {
    if (vs->delay_ticks) { // simulate PS1 SPU key on latency
        vs->delay_ticks--;
        return;
    }
    if (vs->key_off && vs->env_state != ADSR_OFF) {
        vs->env_state = ADSR_RELEASE;
    }

    // the PS1 SPU has an internal counter, shared across all states, that
    // allows to trigger a change based on the selected ADSR rate.
    // adsr_denominator(rate) is always a power of two, so bitmask is bit-exact
    // and avoids >1M integer divides/sec at 24 voices @ 44.1 kHz.
    unsigned ctr = ++vs->env_counter;
#define ADSR_FIRES(rate) ((ctr & (adsr_denominator(rate) - 1u)) == 0u)

    switch (vs->env_state) {
    case ADSR_ATTACK: {
        int attack_rate = (vs->adsr_lo >> 8) & 0x7F;
        int attack_exp = (vs->adsr_lo >> 15) & 1;
        int rate = attack_rate;
        if (attack_exp && vs->env_vol >= 0x6000) {
            rate += 8;
        }
        if (ADSR_FIRES(rate)) {
            vs->env_vol += adsr_num_increase(rate);
            if (vs->env_vol >= 0x7FFF) {
                vs->env_vol = 0x7FFF;
                vs->env_state = ADSR_DECAY;
            }
        }
        break;
    }
    case ADSR_DECAY: {
        int decay_rate = (vs->adsr_lo >> 4) & 0x0F;
        int rate = decay_rate * 4; // decay is always exponential decrease
        if (ADSR_FIRES(rate)) {
            vs->env_vol += (adsr_num_decrease(rate) * vs->env_vol) >> 15;
            if (vs->env_vol < 0) {
                vs->env_vol = 0;
            }
            int sustain_level = vs->adsr_lo & 0x0F;
            if (((vs->env_vol >> 11) & 0xF) <= sustain_level) {
                vs->env_state = ADSR_SUSTAIN;
            }
        }
        break;
    }
    case ADSR_SUSTAIN: {
        int sustain_rate = (vs->adsr_hi >> 6) & 0x7F;
        int sustain_dec = (vs->adsr_hi >> 14) & 1;
        int sustain_exp = (vs->adsr_hi >> 15) & 1;
        int rate = sustain_rate;
        if (!sustain_dec) {
            if (sustain_exp && vs->env_vol >= 0x6000) {
                rate += 8;
            }
            if (ADSR_FIRES(rate)) {
                vs->env_vol += adsr_num_increase(rate);
                if (vs->env_vol > 0x7FFF) {
                    vs->env_vol = 0x7FFF;
                }
            }
        } else {
            if (ADSR_FIRES(rate)) {
                if (sustain_exp) {
                    vs->env_vol +=
                        (adsr_num_decrease(rate) * vs->env_vol) >> 15;
                } else {
                    vs->env_vol += adsr_num_decrease(rate);
                }
                if (vs->env_vol < 0) {
                    vs->env_vol = 0;
                }
            }
        }
        break;
    }
    case ADSR_RELEASE: {
        int release_rate = vs->adsr_hi & 0x1F;
        int rate = release_rate * 4;
        if (ADSR_FIRES(rate)) {
            int release_exp = (vs->adsr_hi >> 5) & 1;
            if (release_exp) {
                vs->env_vol += (adsr_num_decrease(rate) * vs->env_vol) >> 15;
            } else {
                vs->env_vol += adsr_num_decrease(rate);
            }
            if (vs->env_vol <= 0) {
                vs->env_vol = 0;
                vs->env_state = ADSR_OFF;
                vs->active = 0;
            }
        }
        break;
    }
    default:
        break;
    }
#undef ADSR_FIRES
}

// Advance voice `vs` by one output-rate tick (44.1 kHz) and return its
// pitch-resampled, gauss-interpolated short sample. Caller sets `vs->sinc`.
static PSYZ_SPU_IRAM inline short voice_step_sinc(VoiceState* vs) {
    // consume decoded samples until the pitch counter is below 1.0
    while (vs->spos >= 0x10000) {
        if (!voice_decode_one_sample(vs)) {
            // Voice stopped mid-decode; flush remaining ticks as zero.
            vs->spos = 0;
            break;
        }
        vs->spos -= 0x10000;
    }

    // GAUSS interpolation
    int vl = (vs->spos >> 6) & ~3;
    int g0 = vs->gwin[vs->gpos & 3];
    int g1 = vs->gwin[(vs->gpos + 1) & 3];
    int g2 = vs->gwin[(vs->gpos + 2) & 3];
    int g3 = vs->gwin[(vs->gpos + 3) & 3];
    int acc = (spu_gauss_tbl[vl + 0] * g0) & ~2047;
    acc += (spu_gauss_tbl[vl + 1] * g1) & ~2047;
    acc += (spu_gauss_tbl[vl + 2] * g2) & ~2047;
    acc += (spu_gauss_tbl[vl + 3] * g3) & ~2047;
    vs->spos += vs->sinc;
    return clamp16(acc >> 12);
}

static inline int voice_vol(unsigned short reg) {
    if (reg & 0x8000) {
        // https://problemkaputt.de/psxspx-spu-volume-and-adsr-generator.htm
        LOG_ONCE("voice volume bit15 not implemented");
        return 0;
    }
    int v = reg & 0x7FFF;
    if (v & 0x4000) { // bit14 is sign for values -0x4000 to 0x3FFF
        v -= 0x8000;
    }
    return v;
}

#define SPU_MIX_BLOCK 256

// Block-batched SPU synthesis: keeps each active voice hot in registers/DRAM,
// hoists register reads out of the inner sample loop, and on ESP32-P4 mixes
// voices via 128-bit PIE SIMD (8 samples/iter) while preserving exact capture
// buffer and SPUSTAT semantics.
static PSYZ_SPU_IRAM void spu_render_block(short* out, int chunk) {
    SPU_RXX* rxx = (SPU_RXX*)&_spu_RXX->rxx;
    unsigned short spucnt = rxx->spucnt;
    int spu_unmuted = (spucnt & SPU_CTRL_MASK_MUTE_SPU) != 0;
    int cd_enabled = (spucnt & SPU_CTRL_MASK_CD_AUDIO_ENABLE) != 0;
    int main_vol_l = clamp15(rxx->main_vol.left);
    int main_vol_r = clamp15(rxx->main_vol.right);
    int cd_vol_l = rxx->cd_vol.left;
    int cd_vol_r = rxx->cd_vol.right;

#if PSYZ_P4_SPU_PIE_MIX
    PSYZ_SPU_DRAM static int16_t mix_l[SPU_MIX_BLOCK] __attribute__((aligned(16)));
    PSYZ_SPU_DRAM static int16_t mix_r[SPU_MIX_BLOCK] __attribute__((aligned(16)));
    PSYZ_SPU_DRAM static int16_t tmp_l[SPU_MIX_BLOCK] __attribute__((aligned(16)));
    PSYZ_SPU_DRAM static int16_t tmp_r[SPU_MIX_BLOCK] __attribute__((aligned(16)));
    memset(mix_l, 0, (size_t)chunk * sizeof(int16_t));
    memset(mix_r, 0, (size_t)chunk * sizeof(int16_t));
#else
    PSYZ_SPU_DRAM static int32_t mix_l[SPU_MIX_BLOCK];
    PSYZ_SPU_DRAM static int32_t mix_r[SPU_MIX_BLOCK];
    memset(mix_l, 0, (size_t)chunk * sizeof(int32_t));
    memset(mix_r, 0, (size_t)chunk * sizeof(int32_t));
#endif
    PSYZ_SPU_DRAM static short v1_cap[SPU_MIX_BLOCK];
    PSYZ_SPU_DRAM static short v3_cap[SPU_MIX_BLOCK];
    int has_v1 = spu_voices[1].active;
    int has_v3 = spu_voices[3].active;
    if (!has_v1) memset(v1_cap, 0, (size_t)chunk * sizeof(short));
    if (!has_v3) memset(v3_cap, 0, (size_t)chunk * sizeof(short));

    // Voice-outer synthesis loop with register-hoisted pitch/gauss state
    for (int v = 0; v < PSYZ_SPU_NUM_VOICES; v++) {
        VoiceState* vs = &spu_voices[v];
        if (!vs->active)
            continue;

        unsigned pitch = rxx->voice[v].pitch & 0x3FFF;
        unsigned sinc = pitch ? (pitch << 4) : 1u;
        vs->sinc = sinc;
        int vl = voice_vol(rxx->voice[v].volume.left);
        int vr = voice_vol(rxx->voice[v].volume.right);
        short* cap_dst = (v == 1) ? v1_cap : ((v == 3) ? v3_cap : NULL);

        unsigned spos = vs->spos;
        u8 gpos = vs->gpos;
        int g0 = vs->gwin[0], g1 = vs->gwin[1], g2 = vs->gwin[2], g3 = vs->gwin[3];
        int active_samples = 0;

        for (int i = 0; i < chunk; i++) {
            if (!vs->active) {
                if (cap_dst) cap_dst[i] = 0;
#if PSYZ_P4_SPU_PIE_MIX
                if (spu_unmuted) { tmp_l[i] = 0; tmp_r[i] = 0; }
#endif
                continue;
            }
            if (spos >= 0x10000u) {
                vs->spos = spos;
                vs->gpos = gpos;
                vs->gwin[0] = (short)g0; vs->gwin[1] = (short)g1;
                vs->gwin[2] = (short)g2; vs->gwin[3] = (short)g3;
                while (spos >= 0x10000u) {
                    if (!voice_decode_one_sample(vs)) {
                        spos = 0;
                        break;
                    }
                    spos -= 0x10000u;
                }
                gpos = vs->gpos;
                g0 = vs->gwin[0]; g1 = vs->gwin[1];
                g2 = vs->gwin[2]; g3 = vs->gwin[3];
            }

            int vidx = (int)(spos >> 6) & ~3;
            const int* gt = &spu_gauss_tbl[vidx];
            int acc;
            switch (gpos & 3) {
            case 0:
                acc = ((gt[0] * g0) & ~2047) + ((gt[1] * g1) & ~2047) +
                      ((gt[2] * g2) & ~2047) + ((gt[3] * g3) & ~2047);
                break;
            case 1:
                acc = ((gt[0] * g1) & ~2047) + ((gt[1] * g2) & ~2047) +
                      ((gt[2] * g3) & ~2047) + ((gt[3] * g0) & ~2047);
                break;
            case 2:
                acc = ((gt[0] * g2) & ~2047) + ((gt[1] * g3) & ~2047) +
                      ((gt[2] * g0) & ~2047) + ((gt[3] * g1) & ~2047);
                break;
            default:
                acc = ((gt[0] * g3) & ~2047) + ((gt[1] * g0) & ~2047) +
                      ((gt[2] * g1) & ~2047) + ((gt[3] * g2) & ~2047);
                break;
            }
            spos += sinc;
            short s = clamp16(acc >> 12);

            voice_envelope_step(vs);
            if (vs->env_state == ADSR_OFF) {
                s = 0;
            }
            if (cap_dst) {
                cap_dst[i] = s;
            }
            if (spu_unmuted) {
                int sv = ((int)s * vs->env_vol) >> 15;
#if PSYZ_P4_SPU_PIE_MIX
                tmp_l[i] = (int16_t)((sv * vl) >> 15);
                tmp_r[i] = (int16_t)((sv * vr) >> 15);
#else
                mix_l[i] += (sv * vl) >> 15;
                mix_r[i] += (sv * vr) >> 15;
#endif
            }
            active_samples = i + 1;
        }

        vs->spos = spos;
        vs->gpos = gpos;
        rxx->voice[v].volumex = (unsigned short)vs->env_vol;

#if PSYZ_P4_SPU_PIE_MIX
        if (spu_unmuted && active_samples > 0) {
            int blocks8 = chunk >> 3;
            if (blocks8 > 0) {
                psyz_pie_add_s16_sat_aligned(mix_l, tmp_l, blocks8);
                psyz_pie_add_s16_sat_aligned(mix_r, tmp_r, blocks8);
            }
            for (int i = blocks8 << 3; i < chunk; i++) {
                mix_l[i] = clamp16((int)mix_l[i] + (int)tmp_l[i]);
                mix_r[i] = clamp16((int)mix_r[i] + (int)tmp_r[i]);
            }
        }
#endif
    }

    // CD pull + master volume + capture ring pass
    for (int i = 0; i < chunk; i++) {
        if (spu.cd_ring_count < CD_RING_LOW_WATER) {
            size_t space = CD_RING_FRAMES - spu.cd_ring_count;
            size_t write_pos =
                (spu.cd_ring_read + spu.cd_ring_count) & CD_RING_MASK;
            size_t cchunk = CD_RING_FRAMES - write_pos;
            if (cchunk > space)
                cchunk = space;
            size_t got =
                Psyz_CdPullSamples(&spu.cd_ring[write_pos * 2], cchunk);
            spu.cd_ring_count += got;
        }

        int cd_left = 0, cd_right = 0;
        if (spu.cd_ring_count > 0) {
            cd_left = spu.cd_ring[spu.cd_ring_read * 2];
            cd_right = spu.cd_ring[spu.cd_ring_read * 2 + 1];
            spu.cd_ring_read = (spu.cd_ring_read + 1) & CD_RING_MASK;
            spu.cd_ring_count--;
        }

        int left_sum = spu_unmuted ? (int)mix_l[i] : 0;
        int right_sum = spu_unmuted ? (int)mix_r[i] : 0;
        if (cd_enabled) {
            left_sum += (cd_left * cd_vol_l) >> 15;
            right_sum += (cd_right * cd_vol_r) >> 15;
        }

        out[i * 2 + 0] = clamp16((left_sum * main_vol_l) >> 14);
        out[i * 2 + 1] = clamp16((right_sum * main_vol_r) >> 14);

        write_capture(0, (short)cd_left);
        write_capture(1, (short)cd_right);
        write_capture(2, v1_cap[i]);
        write_capture(3, v3_cap[i]);

        unsigned prev_pos = spu.capture_pos;
        spu.capture_pos = (prev_pos + 2) & 0x3FF;
        if ((prev_pos ^ spu.capture_pos) & 0x200) {
            rxx->spustat ^= 1u << 11;
        }
    }
}

#ifdef ESP_PLATFORM
// On PSX the RCnt handlers were IRQs on the ONE cpu; on the ESP32 the audio
// pull runs on core 1 and calling the handlers from there races the game
// (VSyncHandler/seq tickers touch GPU queues and prim chains). Samples are
// accumulated here and ticked from the game thread (Psyz_VideoVSync).
volatile int psyz_pending_rcnt;
#endif

PSYZ_SPU_IRAM void Psyz_SpuPullSamples(short* out, int num_frames) {
    if (!spu.initialized) {
        memset(out, 0, num_frames * 2 * sizeof(short));
        return;
    }
#ifdef ESP_PLATFORM
    psyz_pending_rcnt += num_frames;
#else
    Psyz_RcntAdd(num_frames);
#endif
    int pos = 0;
    while (pos < num_frames) {
        int chunk = num_frames - pos;
        if (chunk > SPU_MIX_BLOCK)
            chunk = SPU_MIX_BLOCK;
        spu_render_block(&out[pos * 2], chunk);
        pos += chunk;
    }
}
