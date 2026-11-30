/*
 * ESP32-P4 / ESP-IDF Platform Glue for PSY-Z.
 *
 * Provides ESP-IDF logging (`psyz_log`), FreeRTOS audio mutex (`Psyz_AudioLock`
 * / `Psyz_AudioUnlock`), and weak default stubs for board-specific hooks
 * (`Psyz_VideoVSync`, `Psyz_AudioInit`, `MyPadInit`, `InitPlatform`) so
 * standalone ESP32-P4 projects link out of the box and games can override any
 * hook with their own board HAL.
 */
#include <stdarg.h>
#include <stdio.h>

#include <psyz.h>
#include <psyz/log.h>

#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "psyz_p4_gpu.h"

LOG_LEVEL psyz_logLevel = LOG_LEVEL_W;

static const char* TAG = "psyz";

__attribute__((weak)) void psyz_log(unsigned int level, const char* file,
                                    unsigned int line, const char* func,
                                    const char* fmt, ...) {
    (void)file;
    (void)line;
    esp_log_level_t el = ESP_LOG_INFO;
    switch (level) {
    case LOG_LEVEL_D: el = ESP_LOG_DEBUG; break;
    case LOG_LEVEL_I: el = ESP_LOG_INFO; break;
    case LOG_LEVEL_W: el = ESP_LOG_WARN; break;
    default:          el = ESP_LOG_ERROR; break;
    }
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    esp_log_write(el, TAG, "%s: %s\n", func ? func : "psyz", buf);
}

static SemaphoreHandle_t s_audio_mtx = NULL;

__attribute__((weak)) int Psyz_AudioInit(void) {
    if (!s_audio_mtx) {
        s_audio_mtx = xSemaphoreCreateRecursiveMutex();
    }
    return s_audio_mtx ? 0 : -1;
}

__attribute__((weak)) void Psyz_AudioLock(void) {
    if (!s_audio_mtx) {
        s_audio_mtx = xSemaphoreCreateRecursiveMutex();
    }
    if (s_audio_mtx) {
        xSemaphoreTakeRecursive(s_audio_mtx, portMAX_DELAY);
    }
}

__attribute__((weak)) void Psyz_AudioUnlock(void) {
    if (s_audio_mtx) {
        xSemaphoreGiveRecursive(s_audio_mtx);
    }
}

__attribute__((weak)) int Psyz_VideoVSync(int mode) {
    static unsigned int s_frame_cnt = 0;
    if (mode < 0) {
        return (int)(esp_timer_get_time() / 16667LL);
    }
    if (mode == 0) {
        s_frame_cnt++;
    }
    return (int)s_frame_cnt;
}

__attribute__((weak)) void MyPadInit(int mode) { (void)mode; }

__attribute__((weak)) void Psyz_PadsPoll(void) {}

__attribute__((weak)) void InitPlatform(void) {
    Psyz_AudioInit();
    Psyz_P4_GpuInit();
}
