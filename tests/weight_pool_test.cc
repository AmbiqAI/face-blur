/* weight_pool: bump allocation, alignment, exhaustion, the low-resolution benefit rule and its counters. */
#include <cstdint>
#include <cstdio>

#include "weight_pool.h"

static int g_checks = 0;
static int g_failures = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

#if NSX_FB_WEIGHT_POOL_BYTES == 0

int main() {
    weight_stage_reset();
    CHECK(weight_stage_capacity() == 0u);
    CHECK(weight_stage_alloc(1u) == nullptr);
    CHECK(weight_stage_alloc_for(16u, 4096u) == nullptr);
    CHECK(weight_stage_used() == 0u);
    CHECK(g_ws_staged_bytes == 0u);
    std::printf("weight_pool_test (pool disabled): %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

#else

static bool aligned16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static void test_alloc_and_alignment() {
    weight_stage_reset();
    const size_t cap = weight_stage_capacity();
    CHECK(cap == NSX_FB_WEIGHT_POOL_BYTES);
    CHECK(weight_stage_alloc(0u) == nullptr);
    CHECK(weight_stage_alloc(cap + 1u) == nullptr);
    CHECK(weight_stage_alloc(SIZE_MAX) == nullptr);
    CHECK(weight_stage_used() == 0u);

    auto *a = static_cast<uint8_t *>(weight_stage_alloc(1u));
    auto *b = static_cast<uint8_t *>(weight_stage_alloc(1u));
    CHECK(a != nullptr && b != nullptr && aligned16(a) && aligned16(b));
    CHECK(b - a == 16);
    CHECK(weight_stage_used() == 17u);
    CHECK(g_ws_staged_bytes == 2u);
}

static void test_exhaustion() {
    weight_stage_reset();
    const size_t cap = weight_stage_capacity();
    CHECK(weight_stage_alloc(cap) != nullptr);
    CHECK(weight_stage_used() == cap);
    CHECK(weight_stage_alloc(1u) == nullptr);
    CHECK(g_ws_nospace_bytes == 1u);

    /* Alignment padding counts: cap - 16 after one byte leaves only cap - 16 usable. */
    weight_stage_reset();
    CHECK(weight_stage_alloc(1u) != nullptr);
    CHECK(weight_stage_alloc(cap - 15u) == nullptr);
    CHECK(weight_stage_alloc(cap - 16u) != nullptr);
    CHECK(weight_stage_used() == cap);
    CHECK(g_ws_nospace_bytes == cap - 15u);
}

static void test_benefit_rule() {
    weight_stage_reset();
    const uint32_t low = kWeightPoolMinPositions - 1u;
    const size_t big = kWeightPoolLowResMaxBytes + 1u;
    CHECK(weight_stage_alloc_for(big, low) == nullptr);
    CHECK(weight_stage_alloc_for(big, 0u) == nullptr);
    CHECK(g_ws_skipped_bytes == 2u * big);
    CHECK(weight_stage_used() == 0u);
    CHECK(weight_stage_alloc_for(kWeightPoolLowResMaxBytes, low) != nullptr);
    CHECK(weight_stage_alloc_for(big, kWeightPoolMinPositions) != nullptr);
    CHECK(weight_stage_alloc_for(64u, 0u) != nullptr);
    CHECK(g_ws_skipped_bytes == 2u * big);
    CHECK(g_ws_staged_bytes == kWeightPoolLowResMaxBytes + big + 64u);
}

static void test_reset() {
    weight_stage_reset();
    CHECK(weight_stage_alloc(32u) != nullptr);
    CHECK(weight_stage_alloc_for(kWeightPoolLowResMaxBytes + 1u, 0u) == nullptr);
    weight_stage_reset();
    CHECK(weight_stage_used() == 0u);
    CHECK(g_ws_staged_bytes == 0u && g_ws_skipped_bytes == 0u && g_ws_nospace_bytes == 0u);
    void *first = weight_stage_alloc(16u);
    weight_stage_reset();
    CHECK(weight_stage_alloc(16u) == first);
}

int main() {
    test_alloc_and_alignment();
    test_exhaustion();
    test_benefit_rule();
    test_reset();
    std::printf("weight_pool_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

#endif
