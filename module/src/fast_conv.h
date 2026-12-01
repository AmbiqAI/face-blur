#pragma once

#include <cstdint>

/*
 * Input fusion (aot_runner.cc): while bound, the model's stem builds its patches with gather(ctx, oy, ox, kh, kw,
 * dst) (kh rows of kw * in_c bytes) straight from the frame instead of reading an input tensor. bind returns false
 * when the model has no such stem. fast_conv_unbind_input() returns whether an invoke used the binding (even if
 * its gather then failed, which fails that invoke); false means nothing used it and the caller must fill the input
 * tensor and invoke again.
 */
typedef int (*FastConvGather)(void *ctx, int32_t oy, int32_t ox, int32_t kh, int32_t kw, int8_t *dst);
bool fast_conv_bind_input(const void *input, FastConvGather gather, void *ctx);
bool fast_conv_unbind_input();
