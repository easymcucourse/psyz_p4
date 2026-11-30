// Hardware-accelerated implementation of SquareRoot using native C math
// functions. This provides faster execution on modern hardware compared to
// lookup tables. On ESP32-P4 (RV32F single-precision FPU), uses hardware
// fsqrt.s (sqrtf) with exact integer refinement instead of software double.

#include <psyz.h>
#include <libgte.h>
#include <psyz/log.h>
#include <math.h>
#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#include "esp_attr.h"
#define PSYZ_SQRT_IRAM IRAM_ATTR
#else
#define PSYZ_SQRT_IRAM
#endif

#if defined(CONFIG_IDF_TARGET_ESP32P4) || (defined(__riscv_flen) && __riscv_flen == 32)
#define PSYZ_USE_SINGLE_FPU_SQRT 1
#endif

PSYZ_SQRT_IRAM long SquareRoot0_impl(long a) {
    if (a == 0) {
        return 0;
    }
    if (a < 0) {
        WARNF("SquareRoot0(%ld) negative value", a);
        return 0;
    }

#ifdef PSYZ_USE_SINGLE_FPU_SQRT
    // RV32F hardware fsqrt.s + exact integer correction for full 31-bit range
    unsigned long ua = (unsigned long)a;
    unsigned long r = (unsigned long)sqrtf((float)ua);
    unsigned long long r1 = (unsigned long long)(r + 1u);
    if (r1 * r1 <= (unsigned long long)ua) {
        r++;
    } else if ((unsigned long long)r * (unsigned long long)r > (unsigned long long)ua) {
        r--;
    }
    return (long)r;
#else
    // Use native sqrt function
    double result = sqrt((double)a);
    return (long)result;
#endif
}

PSYZ_SQRT_IRAM long SquareRoot12_impl(long a) {
    if (a == 0) {
        return 0;
    }
    if (a < 0) {
        WARNF("SquareRoot12(%ld) negative value", a);
        return 0;
    }

    // For .12 fixed point: result = sqrt(a) * 2^6
    // Since sqrt(a * 2^12) = sqrt(a) * 2^6
#ifdef PSYZ_USE_SINGLE_FPU_SQRT
    float result = sqrtf((float)a);
    return (long)(result * 64.0f); // * 2^6
#else
    double result = sqrt((double)a);
    return (long)(result * 64.0); // * 2^6
#endif
}
