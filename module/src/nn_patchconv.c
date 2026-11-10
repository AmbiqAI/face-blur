#if defined(__ARM_FEATURE_MVE)
/* Non-overlapping patch convolution (the model's stem): Helium vmladava over gathered patches. */
#include <string.h>

#include <arm_mve.h>

#include "arm_nnsupportfunctions.h"
#include "nn_kernels.h"

static inline int32x4_t finish4(int32x4_t acc, int32x4_t mult, int32x4_t shift,
                                int32x4_t out_offset, int32x4_t act_min, int32x4_t act_max) {
    int32x4_t r = arm_requantize_mve_32x4(acc, mult, shift);
    r = vaddq_s32(r, out_offset);
    r = vmaxq_s32(r, act_min);
    return vminq_s32(r, act_max);
}

int nn_patchconv_s8_check(const nn_patchconv_params_t *p) {
    if (p == NULL) return -1;
    if (p->in_h <= 0 || p->in_w <= 0 || p->in_c <= 0 || p->kh <= 0 || p->kw <= 0) return -1;
    if (p->out_h <= 0 || p->out_w <= 0 || p->out_c <= 0 || (p->out_c & 3) != 0) return -1;
    const int32_t k = p->kh * p->kw * p->in_c;
    if ((k & 15) != 0 || k > NN_PATCHCONV_MAX_K) return -1;
    if (p->out_h * p->kh > p->in_h || p->out_w * p->kw > p->in_w) return -1;
    if (p->act_min < -128 || p->act_max > 127 || p->act_min > p->act_max) return -1;
    if (p->output_zero_point < -128 || p->output_zero_point > 127) return -1;
    return 0;
}

/* Copies the kh rows of one patch into dst back to back (predicated vector copies, no calls). */
static void gather_patch(const nn_patchconv_params_t *p, const int8_t *input, int32_t oy, int32_t ox,
                         int8_t *dst) {
    const int32_t row = p->kw * p->in_c;
    const int8_t *src = input + (((size_t)oy * p->kh) * p->in_w + (size_t)ox * p->kw) * p->in_c;
    const size_t in_row = (size_t)p->in_w * (size_t)p->in_c;
    for (int32_t r = 0; r < p->kh; ++r, src += in_row, dst += row) {
        for (int32_t i = 0; i < row; i += 16) {
            const mve_pred16_t keep = vctp8q((uint32_t)(row - i));
            vstrbq_p_s8(dst + i, vldrbq_z_s8(src + i, keep), keep);
        }
    }
}

/* Four filters against one (pairs == 1) or two (pairs == 2) gathered patches. */
static inline __attribute__((always_inline)) void patch4(const int8_t *restrict xa, const int8_t *restrict xb,
                                                         const int8_t *restrict w, int32_t k, int32_t pairs,
                                                         int32_t *acc) {
    const int8_t *w0 = w, *w1 = w + k, *w2 = w + 2 * k, *w3 = w + 3 * k;
    int32_t a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
    int32_t b0 = acc[4], b1 = acc[5], b2 = acc[6], b3 = acc[7];
    for (int32_t i = 0; i < k; i += 16) {
        const int8x16_t f0 = vldrbq_s8(w0 + i);
        const int8x16_t f1 = vldrbq_s8(w1 + i);
        const int8x16_t f2 = vldrbq_s8(w2 + i);
        const int8x16_t f3 = vldrbq_s8(w3 + i);
        const int8x16_t x = vldrbq_s8(xa + i);
        a0 = vmladavaq_s8(a0, x, f0);
        a1 = vmladavaq_s8(a1, x, f1);
        a2 = vmladavaq_s8(a2, x, f2);
        a3 = vmladavaq_s8(a3, x, f3);
        if (pairs == 2) {
            const int8x16_t y = vldrbq_s8(xb + i);
            b0 = vmladavaq_s8(b0, y, f0);
            b1 = vmladavaq_s8(b1, y, f1);
            b2 = vmladavaq_s8(b2, y, f2);
            b3 = vmladavaq_s8(b3, y, f3);
        }
    }
    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
    acc[4] = b0; acc[5] = b1; acc[6] = b2; acc[7] = b3;
}

int nn_patchconv_s8(const nn_patchconv_params_t *p, const int8_t *input, const int8_t *filter,
                    const int32_t *bias, const int32_t *mult, const int32_t *shift, int8_t *patch_buf,
                    int8_t *output, nn_patch_gather_fn gather, void *gather_ctx) {
    if (nn_patchconv_s8_check(p) != 0 || (input == NULL && gather == NULL) || filter == NULL || bias == NULL || mult == NULL ||
        shift == NULL || patch_buf == NULL || output == NULL || (((uintptr_t)patch_buf) & 15u) != 0u) {
        return -1;
    }
    const int32_t k = p->kh * p->kw * p->in_c;
    const int32_t oc = p->out_c;
    const int32x4_t out_offset = vdupq_n_s32(p->output_zero_point);
    const int32x4_t act_min = vdupq_n_s32(p->act_min);
    const int32x4_t act_max = vdupq_n_s32(p->act_max);
    int8_t *xa = patch_buf;
    int8_t *xb = patch_buf + k;
    for (int32_t oy = 0; oy < p->out_h; ++oy) {
        int8_t *out = output + (size_t)oy * p->out_w * oc;
        for (int32_t ox = 0; ox < p->out_w; ox += 2, out += 2 * oc) {
            const int32_t pairs = ox + 1 < p->out_w ? 2 : 1;
            if (gather != NULL) {
                if (gather(gather_ctx, oy, ox, p->kh, p->kw, xa) != 0 ||
                    (pairs == 2 && gather(gather_ctx, oy, ox + 1, p->kh, p->kw, xb) != 0)) {
                    return -1;
                }
            } else {
                gather_patch(p, input, oy, ox, xa);
                if (pairs == 2) {
                    gather_patch(p, input, oy, ox + 1, xb);
                }
            }
            for (int32_t c = 0; c < oc; c += 4) {
                int32_t acc[8] = {bias[c], bias[c + 1], bias[c + 2], bias[c + 3],
                                  bias[c], bias[c + 1], bias[c + 2], bias[c + 3]};
                if (pairs == 2) {
                    patch4(xa, xb, filter + (size_t)c * k, k, 2, acc);
                } else {
                    patch4(xa, xb, filter + (size_t)c * k, k, 1, acc);
                }
                const int32x4_t m = vldrwq_s32(mult + c);
                const int32x4_t sh = vldrwq_s32(shift + c);
                vstrbq_s32(out + c, finish4(vldrwq_s32(acc), m, sh, out_offset, act_min, act_max));
                if (pairs == 2) {
                    vstrbq_s32(out + oc + c, finish4(vldrwq_s32(acc + 4), m, sh, out_offset, act_min, act_max));
                }
            }
        }
    }
    return 0;
}
#endif /* __ARM_FEATURE_MVE */
