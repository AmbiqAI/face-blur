#pragma once
/*
 * Standalone int8 Helium kernels (plain C, no TFLM types). Results are
 * bit-exact with the CMSIS-NN kernels: the same integer arithmetic, the same
 * arm_requantize helpers.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 3x3 depthwise convolution, NHWC int8, depth multiplier 1 (in_c == channels)
 * or a single input channel broadcast to every output (in_c == 1). */
typedef struct {
    int32_t in_h, in_w, in_c;
    int32_t out_h, out_w, channels;
    int32_t stride_h, stride_w;
    int32_t pad_h, pad_w; /* top / left padding (TFLite SAME semantics) */
    int32_t input_zero_point, output_zero_point;
    int32_t act_min, act_max;
} nn_dwconv3x3_params_t;

/* Prepared weights. Buffers are caller-allocated with the sizes below;
 * `filter` must be 16-byte aligned. */
typedef struct {
    int16_t *filter;  /* [9][channels] pre-widened taps */
    int32_t *bias;    /* input offset folded in; lane-reordered per 8 channels */
    int32_t *mult;    /* lane-reordered per 8 channels */
    int32_t *shift;   /* lane-reordered per 8 channels */
} nn_dwconv3x3_weights_t;

/* Returns 0 when the parameters are consistent and supported, else -1. */
int nn_dwconv3x3_s8_check(const nn_dwconv3x3_params_t *p);
size_t nn_dwconv3x3_s8_filter_bytes(const nn_dwconv3x3_params_t *p);
size_t nn_dwconv3x3_s8_table_bytes(const nn_dwconv3x3_params_t *p); /* each of bias/mult/shift */
size_t nn_dwconv3x3_s8_scratch_bytes(const nn_dwconv3x3_params_t *p);

/* filter is TFLite layout [1][3][3][channels]; bias/mult/shift per channel. */
int nn_dwconv3x3_s8_prepare(const nn_dwconv3x3_params_t *p, const int8_t *filter,
                            const int32_t *bias, const int32_t *mult, const int32_t *shift,
                            nn_dwconv3x3_weights_t *w);

/* scratch holds three zero-point-padded input rows (nn_dwconv3x3_s8_scratch_bytes); output rows are produced top to bottom. */
int nn_dwconv3x3_s8(const nn_dwconv3x3_params_t *p, const nn_dwconv3x3_weights_t *w,
                    const int8_t *input, int8_t *scratch, int8_t *output);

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

/* Elementwise int8 add of same-shape tensors (TFLite ADD semantics). Each
 * input's offset, left shift and requantization are folded into a 256-entry
 * table; only the sum is requantized. */
#define NN_ADD_LUT_ENTRIES 256

void nn_add_s8_build_lut(int32_t *lut, int32_t input_offset, int32_t left_shift,
                         int32_t multiplier, int32_t shift);

int nn_add_s8(const int8_t *input1, const int8_t *input2, int8_t *output, int32_t count,
              const int32_t *lut1, const int32_t *lut2, int32_t out_multiplier,
              int32_t out_shift, int32_t out_offset, int32_t act_min, int32_t act_max);

#ifdef __cplusplus
}
#endif
