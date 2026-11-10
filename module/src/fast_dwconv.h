#pragma once

#include "tensorflow/lite/micro/micro_common.h"

/* DEPTHWISE_CONV_2D with a fast path for small-channel 3x3 int8 layers. */
TFLMRegistration Register_FAST_DEPTHWISE_CONV_2D();
