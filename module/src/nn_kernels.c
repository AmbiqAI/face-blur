#if defined(__ARM_FEATURE_MVE)
#include "nn_kernels.h"

#include <string.h>

#include <arm_mve.h>

#include "arm_nnsupportfunctions.h"

#define NN_TAPS 9

/* Lane order of an 8-channel block: even channels in the bottom half, odd in
 * the top, matching vmullb/vmullt and vmovnb/vmovnt. */
static int32_t reorder8(int32_t c, int32_t n8) {
    if (c >= n8) {
        return c;
    }
    const int32_t within = c & 7;
    return (c & ~7) + ((within & 1) ? 4 + (within >> 1) : (within >> 1));
}

static int32_t padded_w(const nn_dwconv3x3_params_t *p) {
    const int32_t needed = (p->out_w - 1) * p->stride_w + 3;
    const int32_t with_left = p->in_w + p->pad_w;
    return needed > with_left ? needed : with_left;
}

int nn_dwconv3x3_s8_check(const nn_dwconv3x3_params_t *p) {
    if (p == NULL) return -1;
    if (p->in_h <= 0 || p->in_w <= 0 || p->out_h <= 0 || p->out_w <= 0) return -1;
    if (p->channels <= 0 || (p->channels & 3) != 0) return -1;
    if (p->in_c != 1 && p->in_c != p->channels) return -1;
    if ((p->stride_h != 1 && p->stride_h != 2) || (p->stride_w != 1 && p->stride_w != 2)) return -1;
    if (p->pad_h < 0 || p->pad_h > 2 || p->pad_w < 0 || p->pad_w > 2) return -1;
    if (p->input_zero_point < -128 || p->input_zero_point > 127) return -1;
    if (p->act_min < -128 || p->act_max > 127 || p->act_min > p->act_max) return -1;
    /* Every window must start inside the (top/left padded) input; anything
     * past the bottom/right edge is zero-point padding. */
    if ((p->out_h - 1) * p->stride_h - p->pad_h >= p->in_h) return -1;
    if ((p->out_w - 1) * p->stride_w - p->pad_w >= p->in_w) return -1;
    return 0;
}

size_t nn_dwconv3x3_s8_filter_bytes(const nn_dwconv3x3_params_t *p) {
    return (size_t)NN_TAPS * (size_t)p->channels * sizeof(int16_t);
}

/* Eight extra entries hold the lane-reordered tail block when channels % 8
 * == 4: the last eight channels are then processed as one overlapping block. */
static int32_t has_tail8(const nn_dwconv3x3_params_t *p) {
    return p->in_c != 1 && p->channels >= 8 && (p->channels & 7) == 4;
}

size_t nn_dwconv3x3_s8_table_bytes(const nn_dwconv3x3_params_t *p) {
    return ((size_t)p->channels + 8u) * sizeof(int32_t);
}

/* Three zero-point-padded input rows: the window of one output row. */
size_t nn_dwconv3x3_s8_scratch_bytes(const nn_dwconv3x3_params_t *p) {
    return 3u * (size_t)padded_w(p) * (size_t)p->in_c;
}

int nn_dwconv3x3_s8_prepare(const nn_dwconv3x3_params_t *p, const int8_t *filter,
                            const int32_t *bias, const int32_t *mult, const int32_t *shift,
                            nn_dwconv3x3_weights_t *w) {
    if (nn_dwconv3x3_s8_check(p) != 0 || filter == NULL || bias == NULL || mult == NULL ||
        shift == NULL || w == NULL || w->filter == NULL || w->bias == NULL ||
        w->mult == NULL || w->shift == NULL || (((uintptr_t)w->filter) & 15u) != 0u) {
        return -1;
    }
    const int32_t channels = p->channels;
    const int32_t n8 = p->in_c == 1 ? 0 : (channels / 8) * 8;
    const int32_t input_offset = -p->input_zero_point;
    for (int32_t c = 0; c < channels; ++c) {
        int32_t sum = 0;
        for (int32_t t = 0; t < NN_TAPS; ++t) {
            const int8_t f = filter[t * channels + c];
            w->filter[t * channels + c] = (int16_t)f;
            sum += f;
        }
        const int32_t dst = reorder8(c, n8);
        w->bias[dst] = bias[c] + input_offset * sum;
        w->mult[dst] = mult[c];
        w->shift[dst] = shift[c];
    }
    if (has_tail8(p)) {
        const int32_t base = channels - 8;
        for (int32_t lane = 0; lane < 8; ++lane) {
            const int32_t c = base + (lane < 4 ? 2 * lane : 2 * (lane - 4) + 1);
            const int32_t src = reorder8(c, n8);
            w->bias[channels + lane] = w->bias[src];
            w->mult[channels + lane] = w->mult[src];
            w->shift[channels + lane] = w->shift[src];
        }
    }
    return 0;
}

/* Zero-point padding makes every tap valid: a padded sample contributes
 * zp * f, which the folded bias cancels exactly. Writes padded row pr
 * (padded coordinates) of width pw into row. */
static void pad_row(const nn_dwconv3x3_params_t *p, const int8_t *input, int32_t pr, int32_t pw,
                    int8_t *row) {
    const int32_t in_c = p->in_c;
    const int8_t zp = (int8_t)p->input_zero_point;
    const size_t row_bytes = (size_t)pw * (size_t)in_c;
    const size_t in_row_bytes = (size_t)p->in_w * (size_t)in_c;
    const size_t left = (size_t)p->pad_w * (size_t)in_c;
    const int32_t sy = pr - p->pad_h;
    if (sy < 0 || sy >= p->in_h) {
        memset(row, zp, row_bytes);
        return;
    }
    memset(row, zp, left);
    memcpy(row + left, input + (size_t)sy * in_row_bytes, in_row_bytes);
    memset(row + left + in_row_bytes, zp, row_bytes - left - in_row_bytes);
}

static inline int32x4_t finish4(int32x4_t acc, int32x4_t mult, int32x4_t shift,
                                int32x4_t out_offset, int32x4_t act_min, int32x4_t act_max) {
    int32x4_t r = arm_requantize_mve_32x4(acc, mult, shift);
    r = vaddq_s32(r, out_offset);
    r = vmaxq_s32(r, act_min);
    return vminq_s32(r, act_max);
}

/* One tap of an 8-channel block: widening multiplies into the even (b) and odd (t) lanes. */
#define DW8_TAP(in_ptr, f_ptr)                                    \
    do {                                                          \
        const int16x8_t x_ = vldrbq_s16(in_ptr);                  \
        const int16x8_t f_ = vldrhq_s16(f_ptr);                   \
        acc_b = vaddq_s32(acc_b, vmullbq_int_s16(x_, f_));         \
        acc_t = vaddq_s32(acc_t, vmulltq_int_s16(x_, f_));         \
    } while (0)

/* Eight channels [c0, c0 + 8) of one output row: 16-bit lanes, widening multiplies into even and
 * odd int32 accumulators. Each tap loads, multiplies and accumulates before the next, and the
 * requantization tables are read at the end of each pixel: few vector registers are live, so the
 * compiler does not spill. rows[k] is padded window row k. */
static void dw8_row(const nn_dwconv3x3_params_t *p, const nn_dwconv3x3_weights_t *w,
                    const int8_t *const rows[3], int32_t c0, int32_t table, int8_t *restrict out) {
    const int32_t channels = p->channels;
    const int32_t out_w = p->out_w;
    const int32_t out_offset = p->output_zero_point;
    const int32_t act_min = p->act_min, act_max = p->act_max;
    const int32_t *restrict bias = w->bias + table;
    const int32_t *restrict mult = w->mult + table;
    const int32_t *restrict shift = w->shift + table;
    const int16_t *restrict f = w->filter + c0;
    const int32_t c = channels;
    const size_t step = (size_t)p->stride_w * (size_t)channels;
    const int8_t *r0 = rows[0] + c0;
    const int8_t *r1 = rows[1] + c0;
    const int8_t *r2 = rows[2] + c0;
    out += c0;
    for (int32_t ox = 0; ox < out_w; ++ox, out += channels, r0 += step, r1 += step, r2 += step) {
        /* Opaque per pixel: hoisting the loop-invariant filter and table loads out of the
         * pixel loop would need more vector registers than there are, and spill. */
        const int16_t *fp = f;
        const int32_t *tp = bias;
        __asm__ volatile("" : "+r"(fp), "+r"(tp));
        const int32_t *mp = mult + (tp - bias);
        const int32_t *sp = shift + (tp - bias);
        int32x4_t acc_b = vldrwq_s32(tp);
        int32x4_t acc_t = vldrwq_s32(tp + 4);
        DW8_TAP(r0, fp);
        DW8_TAP(r0 + c, fp + c);
        DW8_TAP(r0 + 2 * c, fp + 2 * c);
        DW8_TAP(r1, fp + 3 * c);
        DW8_TAP(r1 + c, fp + 4 * c);
        DW8_TAP(r1 + 2 * c, fp + 5 * c);
        DW8_TAP(r2, fp + 6 * c);
        DW8_TAP(r2 + c, fp + 7 * c);
        DW8_TAP(r2 + 2 * c, fp + 8 * c);
        int32x4_t r_b = arm_requantize_mve_32x4(acc_b, vldrwq_s32(mp), vldrwq_s32(sp));
        int32x4_t r_t = arm_requantize_mve_32x4(acc_t, vldrwq_s32(mp + 4), vldrwq_s32(sp + 4));
        r_b = vminq_s32(vmaxq_s32(vaddq_n_s32(r_b, out_offset), vdupq_n_s32(act_min)), vdupq_n_s32(act_max));
        r_t = vminq_s32(vmaxq_s32(vaddq_n_s32(r_t, out_offset), vdupq_n_s32(act_min)), vdupq_n_s32(act_max));
        int16x8_t r = vmovnbq_s32(vdupq_n_s16(0), r_b);
        r = vmovntq_s32(r, r_t);
        vstrbq_s16(out, r);
    }
}

/* Four channels [c0, c0 + 4) of one output row in int32 lanes (channel-count tail). */
static void dw4_row(const nn_dwconv3x3_params_t *p, const nn_dwconv3x3_weights_t *w,
                    const int8_t *const rows[3], int32_t c0, int8_t *restrict out) {
    const int32_t channels = p->channels;
    const int32x4_t out_offset = vdupq_n_s32(p->output_zero_point);
    const int32x4_t act_min = vdupq_n_s32(p->act_min);
    const int32x4_t act_max = vdupq_n_s32(p->act_max);
    const int32x4_t bias = vldrwq_s32(w->bias + c0);
    const int32x4_t mult = vldrwq_s32(w->mult + c0);
    const int32x4_t shift = vldrwq_s32(w->shift + c0);
    const int16_t *restrict filter = w->filter + c0;
    const size_t step = (size_t)p->stride_w * (size_t)channels;
    out += c0;
    for (int32_t ox = 0; ox < p->out_w; ++ox, out += channels) {
        int32x4_t acc = bias;
        const int16_t *f = filter;
        for (int32_t ky = 0; ky < 3; ++ky, f += 3 * channels) {
            const int8_t *in = rows[ky] + c0 + (size_t)ox * step;
            for (int32_t kx = 0; kx < 3; ++kx) {
                acc = vaddq_s32(acc, vmulq_s32(vldrbq_s32(in + kx * channels), vldrhq_s32(f + kx * channels)));
            }
        }
        vstrbq_s32(out, finish4(acc, mult, shift, out_offset, act_min, act_max));
    }
}

/* Single input channel broadcast to all outputs, one output row: one scalar sample per tap,
 * sixteen channels (four accumulators) per pass. */
static void dw_broadcast_row(const nn_dwconv3x3_params_t *p, const nn_dwconv3x3_weights_t *w,
                             const int8_t *const rows[3], int8_t *restrict out_row) {
    const int32_t channels = p->channels;
    const int32_t sw = p->stride_w;
    const int32x4_t out_offset = vdupq_n_s32(p->output_zero_point);
    const int32x4_t act_min = vdupq_n_s32(p->act_min);
    const int32x4_t act_max = vdupq_n_s32(p->act_max);
    for (int32_t c0 = 0; c0 < channels; c0 += 16) {
        const int32_t groups = (channels - c0) >= 16 ? 4 : (channels - c0) / 4;
        const int16_t *restrict filter = w->filter + c0;
        int8_t *out = out_row + c0;
        for (int32_t ox = 0; ox < p->out_w; ++ox, out += channels) {
            int32x4_t acc[4];
            for (int32_t g = 0; g < groups; ++g) {
                acc[g] = vldrwq_s32(w->bias + c0 + 4 * g);
            }
            const int16_t *f = filter;
            for (int32_t ky = 0; ky < 3; ++ky) {
                const int8_t *in = rows[ky] + (size_t)ox * sw;
                for (int32_t kx = 0; kx < 3; ++kx, f += channels) {
                    const int32_t x = in[kx];
                    for (int32_t g = 0; g < groups; ++g) {
                        acc[g] = vmlaq_n_s32(acc[g], vldrhq_s32(f + 4 * g), x);
                    }
                }
            }
            for (int32_t g = 0; g < groups; ++g) {
                vstrbq_s32(out + 4 * g, finish4(acc[g], vldrwq_s32(w->mult + c0 + 4 * g),
                                               vldrwq_s32(w->shift + c0 + 4 * g), out_offset, act_min, act_max));
            }
        }
    }
}

int nn_dwconv3x3_s8(const nn_dwconv3x3_params_t *p, const nn_dwconv3x3_weights_t *w,
                    const int8_t *input, int8_t *scratch, int8_t *output) {
    if (nn_dwconv3x3_s8_check(p) != 0 || w == NULL || w->filter == NULL || w->bias == NULL ||
        w->mult == NULL || w->shift == NULL || input == NULL || scratch == NULL ||
        output == NULL) {
        return -1;
    }
    const int32_t pw = padded_w(p);
    const size_t row_bytes = (size_t)pw * (size_t)p->in_c;
    const size_t out_row_bytes = (size_t)p->out_w * (size_t)p->channels;
    /* Ring of three padded rows: padded row pr lives in slot pr % 3. */
    int32_t next_row = 0;
    for (int32_t oy = 0; oy < p->out_h; ++oy) {
        const int32_t top = oy * p->stride_h;
        for (; next_row <= top + 2; ++next_row) {
            pad_row(p, input, next_row, pw, scratch + (size_t)(next_row % 3) * row_bytes);
        }
        const int8_t *const rows[3] = {scratch + (size_t)(top % 3) * row_bytes,
                                       scratch + (size_t)((top + 1) % 3) * row_bytes,
                                       scratch + (size_t)((top + 2) % 3) * row_bytes};
        int8_t *out = output + (size_t)oy * out_row_bytes;
        if (p->in_c == 1) {
            dw_broadcast_row(p, w, rows, out);
            continue;
        }
        int32_t c0 = 0;
        for (; c0 + 8 <= p->channels; c0 += 8) {
            dw8_row(p, w, rows, c0, c0, out);
        }
        if (c0 < p->channels) {
            if (has_tail8(p)) {
                dw8_row(p, w, rows, p->channels - 8, p->channels, out);
            } else {
                dw4_row(p, w, rows, c0, out);
            }
        }
    }
    return 0;
}

void nn_add_s8_build_lut(int32_t *lut, int32_t input_offset, int32_t left_shift,
                         int32_t multiplier, int32_t shift) {
    if (lut == NULL) {
        return;
    }
    for (int32_t v = 0; v < NN_ADD_LUT_ENTRIES; ++v) {
        const int32_t x = (int8_t)(uint8_t)v;
        const int32_t shifted = (x + input_offset) * (1 << left_shift);
        lut[v] = arm_nn_requantize(shifted, multiplier, shift);
    }
}

int nn_add_s8(const int8_t *input1, const int8_t *input2, int8_t *output, int32_t count,
              const int32_t *lut1, const int32_t *lut2, int32_t out_multiplier,
              int32_t out_shift, int32_t out_offset, int32_t act_min, int32_t act_max) {
    if (input1 == NULL || input2 == NULL || output == NULL || lut1 == NULL || lut2 == NULL ||
        count < 0 || act_min > act_max) {
        return -1;
    }
    const uint8_t *restrict a = (const uint8_t *)input1;
    const uint8_t *restrict b = (const uint8_t *)input2;
    int8_t *restrict out = output;
    const int32_t *restrict l1 = lut1;
    const int32_t *restrict l2 = lut2;
    /* arm_requantize_mve with the shift split hoisted out of the loop. */
    const int32x4_t left_shift = vdupq_n_s32(out_shift > 0 ? out_shift : 0);
    const int32x4_t right_shift = vdupq_n_s32(out_shift < 0 ? out_shift : 0);
    const int32x4_t offset = vdupq_n_s32(out_offset);
    const int32x4_t vmin = vdupq_n_s32(act_min);
    const int32x4_t vmax = vdupq_n_s32(act_max);
    while (count > 0) {
        const mve_pred16_t p = vctp32q((uint32_t)count);
        const uint32x4_t ia = vldrbq_z_u32(a, p);
        const uint32x4_t ib = vldrbq_z_u32(b, p);
        const int32x4_t sum = vaddq_s32(vldrwq_gather_shifted_offset_z_s32(l1, ia, p),
                                        vldrwq_gather_shifted_offset_z_s32(l2, ib, p));
        int32x4_t r = vqrdmulhq_n_s32(vshlq_s32(sum, left_shift), out_multiplier);
        const int32x4_t fixup = vshrq_n_s32(vandq_s32(r, right_shift), 31);
        r = vrshlq_s32(vqaddq_s32(r, fixup), right_shift);
        r = vminq_s32(vmaxq_s32(vaddq_s32(r, offset), vmin), vmax);
        vstrbq_p_s32(out, r, p);
        a += 4;
        b += 4;
        out += 4;
        count -= 4;
    }
    return 0;
}
#endif /* __ARM_FEATURE_MVE */
