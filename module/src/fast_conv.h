#pragma once

#include "tensorflow/lite/micro/micro_common.h"

/* CONV_2D with a fast path for non-overlapping int8 patch convolutions (the stem); every
 * other convolution runs `stock`. */
TFLMRegistration Register_FAST_CONV_2D(TFLMRegistration stock);
