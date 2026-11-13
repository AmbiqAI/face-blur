#pragma once
/*
 * Stages constant weight tensors into a DTCM pool at Prepare so kernels read
 * weights from tightly coupled memory instead of the SSRAM model buffer
 * (two streams from SSRAM run ~6x slower than one). The pool is reset on
 * every model load; when it is full, tensors stay where they are.
 */
#include <cstddef>

#include "tensorflow/lite/micro/micro_common.h"

void weight_stage_reset();
void *weight_stage_alloc(size_t bytes);
/* Allocates only when staging pays off: a layer with few output positions reads each weight
 * few times, so large weights of such layers stay in NVM and leave the pool to others. */
void *weight_stage_alloc_for(size_t bytes, uint32_t output_positions);
size_t weight_stage_used();

/* Wraps a stock registration: copies the node's weights (input 1) into the
 * pool and repoints the eval tensor before the stock Prepare runs. */
TFLMRegistration Register_STAGED(TFLMRegistration stock);
