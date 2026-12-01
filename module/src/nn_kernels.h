#pragma once
/*
 * The pixel model's stem as a standalone int8 Helium kernel (plain C; a scalar version without MVE). Results are
 * bit-exact with CMSIS-NN's convolution: the same integer arithmetic, the same requantization.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Non-overlapping patch convolution ("patchify" stem): kernel kh x kw with stride kh x kw and
 * no padding, NHWC int8 input, OHWI int8 filter, per-channel requantization. */
#define NN_PATCHCONV_MAX_K 512 /* kh * kw * in_c */
typedef struct {
    int32_t in_h, in_w, in_c;
    int32_t kh, kw;
    int32_t out_h, out_w, out_c;
    int32_t output_zero_point;
    int32_t act_min, act_max;
} nn_patchconv_params_t;

/* Returns 0 when supported: kh * kw * in_c a multiple of 16 and <= NN_PATCHCONV_MAX_K,
 * out_c a multiple of 4, out_h * kh <= in_h and out_w * kw <= in_w. */
int nn_patchconv_s8_check(const nn_patchconv_params_t *p);

/* bias[c] must already include the input offset: bias + (-input_zero_point) * sum(filter[c]).
 * patch_buf: 2 * kh * kw * in_c bytes, 16-byte aligned (fast memory recommended). */
/* With gather != NULL the patch at output (oy, ox) is produced by gather(ctx, oy, ox, kh, kw, dst) instead of
 * being read from input (which may then be NULL); a nonzero return aborts with -1. */
typedef int (*nn_patch_gather_fn)(void *ctx, int32_t oy, int32_t ox, int32_t kh, int32_t kw, int8_t *dst);
int nn_patchconv_s8(const nn_patchconv_params_t *p, const int8_t *input, const int8_t *filter,
                    const int32_t *bias, const int32_t *mult, const int32_t *shift, int8_t *patch_buf,
                    int8_t *output, nn_patch_gather_fn gather, void *gather_ctx);

#ifdef __cplusplus
}
#endif
