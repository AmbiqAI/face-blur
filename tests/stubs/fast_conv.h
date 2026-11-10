#pragma once
/* Host stand-in for the Helium fast_conv binding, controlled by face_blur_api_test.cc. */
#include <cstdint>

typedef int (*FastConvGather)(void *ctx, int32_t oy, int32_t ox, int32_t kh, int32_t kw, int8_t *dst);
bool fast_conv_bind_input(const void *input, FastConvGather gather, void *ctx);
bool fast_conv_unbind_input();
