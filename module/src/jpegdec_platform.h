#pragma once
/*
 * Force-included into third_party/jpegdec/JPEGDEC.cpp (CMake): enables
 * JPEGDEC's Cortex-M DSP paths (HAS_SIMD: __SMLAD/__USAT16 colour
 * conversion and IDCT output stage), which the library only turns on for
 * ARM_MATH_CM4/CM7 builds; the Cortex-M4 and M55 both have that DSP extension.
 */
#include "am_mcu_apollo.h"
#define HAS_SIMD 1
#if defined(__ARM_FEATURE_MVE)
/* Helium 4:2:2 colour conversion (src/jpegdec_mve.c), used by JPEGPutMCU21. */
#define JPEGDEC_MVE_MCU21 1
#ifdef __cplusplus
extern "C"
#endif
void jpegdec_mve_put_mcu21_le(const uint8_t *pY, const uint8_t *pCb, const uint8_t *pCr,
                              uint16_t *out, int pitch);
#endif
