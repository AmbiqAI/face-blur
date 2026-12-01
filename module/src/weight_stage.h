#pragma once
/*
 * Stages constant weight tensors into a DTCM pool at Prepare so kernels read
 * weights from tightly coupled memory instead of the SSRAM model buffer
 * (two streams from SSRAM run ~6x slower than one). The pool is reset on
 * every model load; when it is full, tensors stay where they are.
 */
#include "tensorflow/lite/micro/micro_common.h"
#include "weight_pool.h"

/* Wraps a stock registration: copies the node's weights (input 1) into the
 * pool and repoints the eval tensor before the stock Prepare runs. */
TFLMRegistration Register_STAGED(TFLMRegistration stock);
