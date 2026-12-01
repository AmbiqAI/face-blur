#include "weight_pool.h"

#ifndef NSX_FB_WEIGHT_POOL_BYTES
#define NSX_FB_WEIGHT_POOL_BYTES (48u * 1024u)
#endif

namespace {

/* 0 disables staging (weights stay in NVM), for parts whose TCM holds the tensor arena instead. */
constexpr size_t kPoolBytes = NSX_FB_WEIGHT_POOL_BYTES;
constexpr size_t kAlign = 16u;

uint8_t g_pool[kPoolBytes != 0u ? kPoolBytes : 1u] __attribute__((aligned(16)));
size_t g_used = 0u;

}  // namespace

extern "C" {
volatile uint32_t g_ws_staged_bytes = 0u;
volatile uint32_t g_ws_skipped_bytes = 0u;
volatile uint32_t g_ws_nospace_bytes = 0u;
}

void weight_stage_reset() {
    g_used = 0u;
    g_ws_staged_bytes = 0u;
    g_ws_skipped_bytes = 0u;
    g_ws_nospace_bytes = 0u;
}

void *weight_stage_alloc(size_t bytes) {
    if (bytes == 0u || bytes > kPoolBytes) {
        return nullptr;
    }
    const size_t start = (g_used + kAlign - 1u) & ~(kAlign - 1u);
    if (start > kPoolBytes || bytes > kPoolBytes - start) {
        g_ws_nospace_bytes = g_ws_nospace_bytes + static_cast<uint32_t>(bytes);
        return nullptr;
    }
    g_used = start + bytes;
    g_ws_staged_bytes = g_ws_staged_bytes + static_cast<uint32_t>(bytes);
    return g_pool + start;
}

void *weight_stage_alloc_for(size_t bytes, uint32_t output_positions) {
    if (output_positions < kWeightPoolMinPositions && bytes > kWeightPoolLowResMaxBytes) {
        g_ws_skipped_bytes = g_ws_skipped_bytes + static_cast<uint32_t>(bytes);
        return nullptr;
    }
    return weight_stage_alloc(bytes);
}

size_t weight_stage_used() {
    return g_used;
}

size_t weight_stage_capacity() {
    return kPoolBytes;
}
