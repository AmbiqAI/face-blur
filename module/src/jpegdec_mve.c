#if defined(__ARM_FEATURE_MVE)
/*
 * Helium (MVE) colour conversion for JPEGDEC's full-size 4:2:2 MCU output
 * (JPEGPutMCU21, RGB565 little-endian): 8 pixels per vector, YCbCr -> RGB
 * with the library's ESP32-S3 Q6 constants (R = Y + 90/64 Cr, G = Y - 22/64
 * Cb - 46/64 Cr, B = Y + 113/64 Cb). Called from jpeg.inl through
 * src/jpegdec_platform.h.
 */
#include <stdint.h>

#include <arm_mve.h>

/* pY: two 8x8 luma blocks (bytes 0..63 and 128..191), pCb/pCr: one 8x8 block
 * each whose row r covers output row r, columns c (2 pixels per sample). */
void jpegdec_mve_put_mcu21_le(const uint8_t *pY, const uint8_t *pCb, const uint8_t *pCr,
                              uint16_t *out, int pitch) {
    static const uint16_t kChromaIndex[8] = {0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u};
    const uint16x8_t cidx = vld1q_u16(kChromaIndex);
    const int16x8_t v128 = vdupq_n_s16(128);
    const int16x8_t v255 = vdupq_n_s16(255);
    const int16x8_t v0 = vdupq_n_s16(0);
    const uint16x8_t mask_r = vdupq_n_u16(0xF8u);
    const uint16x8_t mask_g = vdupq_n_u16(0xFCu);
    for (int r = 0; r < 8; ++r) {
        for (int half = 0; half < 2; ++half) {
            const uint8_t *y = pY + (half != 0 ? 128 : 0) + r * 8;
            const uint8_t *cb = pCb + r * 8 + half * 4;
            const uint8_t *cr = pCr + r * 8 + half * 4;
            const int16x8_t Y = vreinterpretq_s16_u16(vldrbq_u16(y));
            const int16x8_t Cb = vsubq_s16(vreinterpretq_s16_u16(vldrbq_gather_offset_u16(cb, cidx)), v128);
            const int16x8_t Cr = vsubq_s16(vreinterpretq_s16_u16(vldrbq_gather_offset_u16(cr, cidx)), v128);
            int16x8_t R = vaddq_s16(Y, vshrq_n_s16(vmulq_n_s16(Cr, 90), 6));
            int16x8_t G = vsubq_s16(Y, vshrq_n_s16(vaddq_s16(vmulq_n_s16(Cb, 22), vmulq_n_s16(Cr, 46)), 6));
            int16x8_t B = vaddq_s16(Y, vshrq_n_s16(vmulq_n_s16(Cb, 113), 6));
            R = vmaxq_s16(vminq_s16(R, v255), v0);
            G = vmaxq_s16(vminq_s16(G, v255), v0);
            B = vmaxq_s16(vminq_s16(B, v255), v0);
            const uint16x8_t pr = vshlq_n_u16(vandq_u16(vreinterpretq_u16_s16(R), mask_r), 8);
            const uint16x8_t pg = vshlq_n_u16(vandq_u16(vreinterpretq_u16_s16(G), mask_g), 3);
            const uint16x8_t pb = vshrq_n_u16(vreinterpretq_u16_s16(B), 3);
            vst1q_u16(out + half * 8, vorrq_u16(vorrq_u16(pr, pg), pb));
        }
        out += pitch;
    }
}
#endif /* __ARM_FEATURE_MVE */
