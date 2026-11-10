#pragma once

#include <cstdint>

#include "tensorflow/lite/micro/micro_common.h"

/* CONV_2D with a fast path for non-overlapping int8 patch convolutions (the stem); every
 * other convolution runs `stock`. */
TFLMRegistration Register_FAST_CONV_2D(TFLMRegistration stock);

/*
 * Input fusion: while bound, a fast patch convolution whose input tensor data is `input` builds its
 * patches with gather(ctx, oy, ox, kh, kw, dst) (kh rows of kw * in_c bytes) instead of reading the tensor,
 * so the caller need not fill it. fast_conv_unbind_input() returns whether that happened; false
 * means the tensor was read (or nothing ran) and the caller must fill it and invoke again.
 */
typedef int (*FastConvGather)(void *ctx, int32_t oy, int32_t ox, int32_t kh, int32_t kw, int8_t *dst);
bool fast_conv_bind_input(const void *input, FastConvGather gather, void *ctx);
bool fast_conv_unbind_input();
