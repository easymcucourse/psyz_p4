# ESP-IDF Component CMakeLists.txt for PSY-Z (ESP32-P4 Port)
#
# For desktop (Linux/macOS/Windows) builds, use psyz/CMakeLists.txt directly.

if(ESP_PLATFORM)
    set(PSYZ_CORE_SRCS
        psyz/src/platform/psyz.c
        psyz/src/psyz/dma.c
        psyz/src/psyz/libapi.c
        psyz/src/psyz/libcard.c
        psyz/src/psyz/libcd.c
        psyz/src/psyz/libetc.c
        psyz/src/psyz/libgpu.c
        psyz/src/psyz/libgs.c
        psyz/src/psyz/libgte.c
        psyz/src/psyz/libpress.c
        psyz/src/psyz/libsn.c
        psyz/src/psyz/libsnd.c
        psyz/src/psyz/libspu.c
        psyz/src/psyz/psyz_spu.c
        # Curated matching PSY-Q decomp sources
        decomp/src/libcard/card.c
        decomp/src/libcard/init.c
        decomp/src/libgpu/sys.c
        decomp/src/libgpu/ext.c
        decomp/src/libgpu/font.c
        decomp/src/libgpu/otag.c
        decomp/src/libgpu/prim.c
        decomp/src/libgpu/tmd.c
        decomp/src/libgte/sincos.c
        decomp/src/libgte/sqrtbl.c
        decomp/src/libgte/geo_00.c
        decomp/src/libgte/geo_01.c
        decomp/src/libgte/ratan.c
        decomp/src/libcd/iso9660.c
        decomp/src/libcd/sys.c
        decomp/src/libcd/toc.c
        decomp/src/libspu/s_cb.c
        decomp/src/libspu/s_crwa.c
        decomp/src/libspu/s_dcb.c
        decomp/src/libspu/s_gtm.c
        decomp/src/libspu/s_gva.c
        decomp/src/libspu/s_i.c
        decomp/src/libspu/s_ih.c
        decomp/src/libspu/s_ini.c
        decomp/src/libspu/s_it.c
        decomp/src/libspu/s_itc.c
        decomp/src/libspu/s_m.c
        decomp/src/libspu/s_m_f.c
        decomp/src/libspu/s_m_init.c
        decomp/src/libspu/s_m_int.c
        decomp/src/libspu/s_m_m.c
        decomp/src/libspu/s_m_util.c
        decomp/src/libspu/s_m_wsa.c
        decomp/src/libspu/s_q.c
        decomp/src/libspu/s_r.c
        decomp/src/libspu/s_rmp.c
        decomp/src/libspu/s_sca.c
        decomp/src/libspu/s_sic.c
        decomp/src/libspu/s_sk.c
        decomp/src/libspu/s_snv.c
        decomp/src/libspu/s_sr.c
        decomp/src/libspu/s_stm.c
        decomp/src/libspu/s_stsa.c
        decomp/src/libspu/s_w.c
        decomp/src/libspu/s_wp.c
        decomp/src/libspu/spu.c
        decomp/src/libspu/sr_gaks.c
    )

    if(CONFIG_PSYZ_GTE_HW_SQRT)
        list(APPEND PSYZ_CORE_SRCS psyz/src/psyz/libgte_hw_sqrt.c)
    else()
        list(APPEND PSYZ_CORE_SRCS psyz/src/psyz/libgte_sw_sqrt.c)
    endif()

    set(PSYZ_ESP_SRCS
        psyz/src/platform/esp32p4/psyz_p4_plat.c
        psyz/src/platform/esp32p4/psyz_p4_dma2d.c
    )
    if(CONFIG_IDF_TARGET_ESP32P4 AND CONFIG_PSYZ_P4_PIE_SIMD)
        list(APPEND PSYZ_ESP_SRCS psyz/src/platform/esp32p4/psyz_p4_pie.S)
    endif()
    if(CONFIG_PSYZ_P4_USE_GPU_BACKEND)
        list(APPEND PSYZ_ESP_SRCS psyz/src/platform/esp32p4/psyz_p4_gpu.c)
    endif()

    idf_component_register(
        SRCS ${PSYZ_CORE_SRCS} ${PSYZ_ESP_SRCS}
        INCLUDE_DIRS
            psyz/include
            psyz/src/platform/esp32p4
        PRIV_INCLUDE_DIRS
            psyz/src
            decomp/include
        LDFRAGMENTS "linker.lf"
        PRIV_REQUIRES
            esp_timer
            esp_hw_support
            esp_mm
            esp_psram
            log
    )

    target_compile_definitions(${COMPONENT_LIB} PUBLIC __psyz)
    target_compile_options(${COMPONENT_LIB} PRIVATE
        -std=gnu17
        -fno-strict-aliasing
    )

    # Matching PSY-Q decomp and upstream PsyZ core sources expect common.h
    # (INCLUDE_ASM) and carry legacy C warnings under ESP-IDF's -Werror=all.
    set_source_files_properties(${PSYZ_CORE_SRCS} PROPERTIES
        COMPILE_OPTIONS "-include;${CMAKE_CURRENT_LIST_DIR}/psyz/include/common.h;-w;-Wno-error;-Wno-incompatible-pointer-types;-Wno-int-conversion;-Wno-implicit-function-declaration"
    )
endif()
