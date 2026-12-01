#include "dct_mode.h"

#include <cmath>
#include <cstring>

#include "am_mcu_apollo.h"
#include "cpu_clock.h"
#include "face_blur_types.h"
#include "face_seg.h"
#include "jpeg_dct.h"
#include "nsx_mem.h"

#ifndef NSX_FB_FAULT_INJECT
#define NSX_FB_FAULT_INJECT 0
#endif

namespace {

constexpr uint32_t kGridW = DCT_MODE_GRID_W;
constexpr uint32_t kGridH = DCT_MODE_GRID_H;
constexpr uint32_t kBlocks = kGridW * kGridH;
constexpr uint32_t kInputBytes = DCT_MODE_GRID_H_PAD * kGridW * JPEG_DCT_INPUT_CHANNELS;
constexpr float kSoftLoRatio = 0.4f; /* weight ramps from hi * kSoftLoRatio up to hi (the face core) */
constexpr uint32_t kMinRadius = 2u;

enum class SlotState : uint8_t { kEmpty, kReady, kSending };

NSX_MEM_SRAM_BSS int16_t g_y[kBlocks * 64u] __attribute__((aligned(16)));
NSX_MEM_SRAM_BSS int16_t g_cb[kBlocks / 2u * 64u] __attribute__((aligned(16)));
NSX_MEM_SRAM_BSS int16_t g_cr[kBlocks / 2u * 64u] __attribute__((aligned(16)));
NSX_MEM_SRAM_BSS uint8_t g_out[2][DCT_MODE_OUT_BYTES] __attribute__((aligned(32)));
jpeg_dct_decoder_t g_dec;
jpeg_dct_encoder_t g_enc;
int32_t g_sat[(kGridW + 1u) * (kGridH + 1u)];
uint8_t g_weights[kBlocks];
uint8_t g_radii[kBlocks];
uint16_t g_queue[kBlocks];
uint8_t g_label[kBlocks];
constexpr uint32_t kMcus = kBlocks / 2u;
uint32_t g_mcu_bits[kMcus + 1u];
uint8_t g_dirty[kMcus];

const jpeg_dct_planes_t kPlanes = {g_y, g_cb, g_cr, kBlocks, kBlocks / 2u, g_mcu_bits, kMcus + 1u, nullptr, 0u};

SlotState g_state[2] = {SlotState::kEmpty, SlotState::kEmpty};
uint32_t g_len[2] = {0u, 0u};
uint32_t g_seq[2] = {0u, 0u};
uint32_t g_next_seq = 1u;

bool g_model_ok = false;
bool g_configured = false;
float g_threshold = kDctDefaultThreshold;
uint8_t g_strength = 40u;
bool g_drop_on_failure = false;
float g_out_scale = 0.0f;
int32_t g_out_zero_point = 0;
uint8_t g_weight_lut[256];
int8_t g_input_lut[256];
bool g_input_identity = false; /* input scale 1, zero point 0: the decoder writes the input itself */
uint32_t g_dropped = 0u;
uint32_t g_fallbacks = 0u;
uint32_t g_inference_errors = 0u;

}  // namespace

#if NSX_FB_FAULT_INJECT
/* Test builds: bit 0 decode fails, 1 inference fails, 2 blur fails, 3 drop policy, 5 encode fails. */
extern "C" volatile uint32_t g_dct_fault_inject;
volatile uint32_t g_dct_fault_inject = 0u;
#define FAULT(bit) ((g_dct_fault_inject & (bit)) != 0u)
#else
#define FAULT(bit) (false)
#endif

namespace {

uint32_t cycles() {
    if ((DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) == 0u || (CoreDebug->DEMCR & CoreDebug_DEMCR_TRCENA_Msk) == 0u) {
        CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
        DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    }
    return DWT->CYCCNT;
}

void say(char *why, size_t why_len, const char *text) {
    if (why != nullptr && why_len > 0u) {
        std::strncpy(why, text, why_len - 1u);
        why[why_len - 1u] = '\0';
    }
}

bool build_weight_lut() {
    const float hi = g_threshold < 0.02f ? 0.02f : g_threshold;
    return face_seg_weight_lut(g_out_scale, g_out_zero_point, hi * kSoftLoRatio, hi, g_weight_lut) == 0;
}

int pick_slot() {
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] == SlotState::kEmpty) {
            return i;
        }
    }
    int slot = -1;
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] == SlotState::kReady && (slot < 0 || g_seq[i] < g_seq[slot])) {
            slot = i;
        }
    }
    return slot;
}

/* Logits -> weights for the 40x30 frame blocks; returns the number of nonzero weights or -1. */
int32_t block_weights(const ModelRunner &runner) {
    ModelOutput out;
    if (!runner.output(0u, &out) || out.dtype != NSXV_DTYPE_INT8 || out.rank != 4u ||
        out.dims[1] != DCT_MODE_GRID_H_PAD || out.dims[2] != kGridW || out.dims[3] != 1u || out.data == nullptr) {
        return -1;
    }
    const int8_t *q = static_cast<const int8_t *>(out.data);
    int32_t set = 0;
    for (uint32_t i = 0u; i < kBlocks; ++i) {
        g_weights[i] = g_weight_lut[static_cast<uint8_t>(q[i] + 128)];
        set += g_weights[i] != 0u;
    }
    return set;
}

/* 8-connected groups of weighted blocks; each block's DC radius grows with its group's extent. */
uint32_t regions_and_radii() {
    std::memset(g_label, 0, sizeof(g_label));
    std::memset(g_radii, 0, sizeof(g_radii));
    uint32_t regions = 0u;
    for (uint32_t seed = 0u; seed < kBlocks; ++seed) {
        if (g_weights[seed] == 0u || g_label[seed] != 0u) {
            continue;
        }
        ++regions;
        uint32_t head = 0u, tail = 0u;
        g_queue[tail++] = static_cast<uint16_t>(seed);
        g_label[seed] = 1u;
        uint32_t x0 = kGridW, y0 = kGridH, x1 = 0u, y1 = 0u;
        while (head < tail) {
            const uint32_t i = g_queue[head++];
            const uint32_t x = i % kGridW, y = i / kGridW;
            x0 = x < x0 ? x : x0;
            x1 = x > x1 ? x : x1;
            y0 = y < y0 ? y : y0;
            y1 = y > y1 ? y : y1;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = static_cast<int>(x) + dx, ny = static_cast<int>(y) + dy;
                    if (nx < 0 || ny < 0 || nx >= static_cast<int>(kGridW) || ny >= static_cast<int>(kGridH)) {
                        continue;
                    }
                    const uint32_t n = static_cast<uint32_t>(ny) * kGridW + static_cast<uint32_t>(nx);
                    if (g_weights[n] != 0u && g_label[n] == 0u && tail < kBlocks) {
                        g_label[n] = 1u;
                        g_queue[tail++] = static_cast<uint16_t>(n);
                    }
                }
            }
        }
        const uint32_t extent = (x1 - x0 > y1 - y0 ? x1 - x0 : y1 - y0) + 1u;
        uint32_t r = (extent * g_strength + 255u) / 256u + 1u;
        r = r < kMinRadius ? kMinRadius : (r > JPEG_DCT_MAX_RADIUS ? JPEG_DCT_MAX_RADIUS : r);
        for (uint32_t k = 0u; k < tail; ++k) {
            g_radii[g_queue[k]] = static_cast<uint8_t>(r);
        }
    }
    return regions;
}

/* Smears every block of the frame and encodes it; false if even that cannot be produced. */
bool fallback(const jpeg_dct_info_t &info, int slot, DctModeResult *result) {
    if (g_drop_on_failure || FAULT(8u)) {
        return false;
    }
    std::memset(g_weights, 255, sizeof(g_weights));
    if (jpeg_dct_blur(&info, &kPlanes, g_weights, nullptr, DCT_MODE_FALLBACK_RADIUS, g_sat,
                      sizeof(g_sat) / sizeof(g_sat[0])) != JPEG_DCT_OK) {
        result->flags |= NSXV_FACE_FLAG_BLUR_FAILED;
        return false;
    }
    uint32_t len = 0u;
    if (jpeg_dct_encode(&info, &g_enc, &kPlanes, nullptr, g_out[slot], DCT_MODE_OUT_BYTES, &len) != JPEG_DCT_OK) {
        return false;
    }
    g_len[slot] = len;
    result->flags |= NSXV_FACE_FLAG_FALLBACK;
    result->regions = 0u;
    ++g_fallbacks;
    return true;
}

DctStageFn g_stage_hook = nullptr;

void report_stage(uint8_t stage) {
    if (g_stage_hook != nullptr) {
        g_stage_hook(stage);
    }
}

/* Every exit from dct_mode_process reports idle, so a failed frame never leaves a stage asserted. */
struct StageIdleOnExit {
    ~StageIdleOnExit() { report_stage(0u); }
};

}  // namespace

bool dct_mode_configure(float score_threshold, uint8_t strength, bool drop_on_failure, char *why, size_t why_len) {
    if (!(score_threshold > 0.0f) || !(score_threshold < 1.0f)) {
        say(why, why_len, "score threshold must be in (0, 1)");
        return false;
    }
    if (strength == 0u) {
        say(why, why_len, "strength must be > 0");
        return false;
    }
    const float previous = g_threshold;
    g_threshold = score_threshold;
    if (g_model_ok && !build_weight_lut()) {
        g_threshold = previous;
        say(why, why_len, "threshold out of range for this model");
        return false;
    }
    g_strength = strength;
    g_drop_on_failure = drop_on_failure;
    g_configured = true;
    dct_mode_invalidate();
    return true;
}

bool dct_mode_model_ok(const ModelRunner &runner, char *why, size_t why_len) {
    g_model_ok = false;
    if (!runner.loaded()) {
        say(why, why_len, "no model loaded");
        return false;
    }
    const ModelInput &in = runner.input();
    if (in.dtype != NSXV_DTYPE_INT8 || in.height != DCT_MODE_GRID_H_PAD || in.width != kGridW ||
        in.channels != JPEG_DCT_INPUT_CHANNELS || in.bytes != kInputBytes || in.data == nullptr || !(in.scale > 0.0f)) {
        say(why, why_len, "DCT face model needs an int8 [1,32,40,66] coefficient input");
        return false;
    }
    ModelOutput out;
    if (runner.output_count() != 1u || !runner.output(0u, &out) || out.dtype != NSXV_DTYPE_INT8 || out.rank != 4u ||
        out.dims[0] != 1u || out.dims[1] != DCT_MODE_GRID_H_PAD || out.dims[2] != kGridW || out.dims[3] != 1u ||
        !(out.scale > 0.0f)) {
        say(why, why_len, "DCT face model needs one int8 [1,32,40,1] output");
        return false;
    }
    g_input_identity = true;
    for (int v = -128; v < 128; ++v) {
        const long q = std::lround(static_cast<float>(v) / in.scale) + in.zero_point;
        g_input_lut[v + 128] = static_cast<int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
        g_input_identity = g_input_identity && g_input_lut[v + 128] == v;
    }
    g_out_scale = out.scale;
    g_out_zero_point = out.zero_point;
    if (!build_weight_lut()) {
        say(why, why_len, "output quantization out of range");
        return false;
    }
    g_model_ok = true;
    return true;
}

bool dct_mode_process(const uint8_t *jpeg, uint32_t jpeg_bytes, ModelRunner &runner, DctInvokeFn invoke,
                      DctModeResult *result) {
    if (result == nullptr) {
        return false;
    }
    std::memset(result, 0, sizeof(*result));
    const int slot = pick_slot();
    if (jpeg == nullptr || jpeg_bytes == 0u || invoke == nullptr || !g_configured || slot < 0) {
        result->flags |= NSXV_FACE_FLAG_DROPPED;
        ++g_dropped;
        return false;
    }
    if (g_state[slot] == SlotState::kReady) {
        ++g_dropped; /* the older, never-sent frame is replaced */
    }
    g_state[slot] = SlotState::kEmpty;
    const StageIdleOnExit stage_guard;
    report_stage(1u);
    DctModeTimings &t = result->timings;
    uint32_t mark = cycles();
    jpeg_dct_info_t info;
    const ModelInput &in = runner.input();
    /* With an identity input quantization the decoder fills the model input as it goes. */
    const bool fused = g_model_ok && runner.loaded() && g_input_identity && in.bytes == kInputBytes &&
                       in.data != nullptr;
    jpeg_dct_planes_t planes = kPlanes;
    if (fused) {
        planes.input = static_cast<int8_t *>(in.data);
        planes.input_len = in.bytes;
    }
    const bool decoded = !FAULT(1u) && jpeg_dct_parse(jpeg, jpeg_bytes, &info) == JPEG_DCT_OK &&
                         info.blocks_w == kGridW && info.blocks_h == kGridH &&
                         jpeg_dct_decode(&info, &g_dec, &planes) == JPEG_DCT_OK;
    t.decode_us = nsxv_cycles_to_us(cycles() - mark);
    if (!decoded) {
        /* No coefficients means nothing to blur: the frame cannot be emitted at all. */
        result->flags |= NSXV_FACE_FLAG_DECODE_FAILED | NSXV_FACE_FLAG_DROPPED;
        ++g_dropped;
        return false;
    }

    mark = cycles();
    bool ok = g_model_ok && runner.loaded() && in.bytes == kInputBytes &&
              (fused || jpeg_dct_to_input_i8(&info, &kPlanes, g_input_lut, static_cast<int8_t *>(in.data),
                                             in.bytes) == JPEG_DCT_OK);
    if (ok) {
        const uint32_t pad = kGridH * kGridW * JPEG_DCT_INPUT_CHANNELS;
        std::memset(static_cast<int8_t *>(in.data) + pad, g_input_lut[128], kInputBytes - pad);
    }
    t.preprocess_us = nsxv_cycles_to_us(cycles() - mark);
    report_stage(3u);
    ok = ok && !FAULT(2u) && invoke(&t.inference_us);
    report_stage(2u);

    mark = cycles();
    int32_t set = ok ? block_weights(runner) : -1;
    if (set > 0) {
        const uint32_t regions = regions_and_radii();
        result->regions = static_cast<uint8_t>(regions > 255u ? 255u : regions);
    }
    t.postprocess_us = nsxv_cycles_to_us(cycles() - mark);

    bool sent = false;
    if (set < 0) {
        result->flags |= NSXV_FACE_FLAG_INFERENCE_FAILED;
        ++g_inference_errors;
    } else {
        mark = cycles();
        const bool blurred = !FAULT(4u) && (set == 0 || jpeg_dct_blur(&info, &kPlanes, g_weights, g_radii, kMinRadius,
                                                                      g_sat, sizeof(g_sat) / sizeof(g_sat[0])) ==
                                                            JPEG_DCT_OK);
        t.blur_us = nsxv_cycles_to_us(cycles() - mark);
        if (!blurred) {
            result->flags |= NSXV_FACE_FLAG_BLUR_FAILED;
        } else {
            mark = cycles();
            /* Only MCUs with a blurred block are re-encoded; the rest is copied from the camera's scan. */
            for (uint32_t m = 0u; m < kMcus; ++m) {
                g_dirty[m] = static_cast<uint8_t>((g_weights[2u * m] | g_weights[2u * m + 1u]) != 0u);
            }
            uint32_t len = 0u;
            sent = !FAULT(32u) && jpeg_dct_encode(&info, &g_enc, &kPlanes, g_dirty, g_out[slot],
                                                  DCT_MODE_OUT_BYTES, &len) == JPEG_DCT_OK;
            t.encode_us = nsxv_cycles_to_us(cycles() - mark);
            g_len[slot] = len;
            if (!sent) {
                result->flags |= NSXV_FACE_FLAG_BLUR_FAILED;
            }
        }
    }
    if (!sent) {
        mark = cycles();
        sent = fallback(info, slot, result);
        t.encode_us += nsxv_cycles_to_us(cycles() - mark);
    }
    if (!sent) {
        result->flags |= NSXV_FACE_FLAG_DROPPED;
        ++g_dropped;
        return false;
    }
    g_state[slot] = SlotState::kReady;
    g_seq[slot] = g_next_seq++;
    result->flags |= NSXV_FACE_FLAG_SANITIZED;
    return true;
}

const uint8_t *dct_mode_claim_send(int *slot, uint32_t *bytes) {
    int best = -1;
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] == SlotState::kReady && (best < 0 || g_seq[i] > g_seq[best])) {
            best = i;
        }
    }
    if (best < 0) {
        return nullptr;
    }
    g_state[best] = SlotState::kSending;
    if (slot != nullptr) {
        *slot = best;
    }
    if (bytes != nullptr) {
        *bytes = g_len[best];
    }
    return g_out[best];
}

void dct_mode_set_stage_hook(DctStageFn hook) {
    g_stage_hook = hook;
}

void dct_mode_release(int slot) {
    if (slot >= 0 && slot < 2 && g_state[slot] == SlotState::kSending) {
        g_state[slot] = SlotState::kEmpty;
    }
}

void dct_mode_invalidate() {
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] != SlotState::kSending) {
            g_state[i] = SlotState::kEmpty;
        }
    }
}

uint32_t dct_mode_dropped() { return g_dropped; }
uint32_t dct_mode_fallbacks() { return g_fallbacks; }
uint32_t dct_mode_inference_errors() { return g_inference_errors; }
