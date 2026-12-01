#pragma once
/*
 * DTCM pool that weight_stage and the fast kernels copy constant weights into
 * (NSX_FB_WEIGHT_POOL_BYTES, 0 = disabled). Bump allocation, 16-byte aligned,
 * reset on every model load. No TFLM dependency, so it is host-testable.
 */
#include <cstddef>
#include <cstdint>

/* Layers below this many output positions keep weights larger than kWeightPoolLowResMaxBytes in NVM. */
constexpr uint32_t kWeightPoolMinPositions = 256u;
constexpr size_t kWeightPoolLowResMaxBytes = 16u * 1024u;

void weight_stage_reset();
void *weight_stage_alloc(size_t bytes);
/* Allocates only when staging pays off: a layer with few output positions reads each weight
 * few times, so large weights of such layers stay in NVM and leave the pool to others. */
void *weight_stage_alloc_for(size_t bytes, uint32_t output_positions);
size_t weight_stage_used();
size_t weight_stage_capacity();

extern "C" {
/* SWD: weight bytes staged into DTCM, kept in NVM by the benefit rule, and refused for lack of space. */
extern volatile uint32_t g_ws_staged_bytes;
extern volatile uint32_t g_ws_skipped_bytes;
extern volatile uint32_t g_ws_nospace_bytes;
}
