#include "face_mode.h"

#include <cstdio>
#include <cstring>

#include "am_mcu_apollo.h"
#include "cpu_clock.h"

#ifndef NSX_FB_FAULT_INJECT
#define NSX_FB_FAULT_INJECT 0
#endif
#include "face_seg.h"
#include "fast_conv.h"
#include "frame_resample.h"
#include "nsx_mem.h"

namespace {

constexpr uint16_t kFrameW = NSXV_FACE_FRAME_WIDTH;
constexpr uint16_t kFrameH = NSXV_FACE_FRAME_HEIGHT;
constexpr uint32_t kFramePixels = static_cast<uint32_t>(kFrameW) * kFrameH;
/* Blur scratch: the finest pyramid level of the whole frame (the fallback, 70 080 B for 320x240)
 * and, during post-processing, the dilation's row distances (S x S) and the component labels. */
constexpr uint32_t kBlurScratchBytes = 72u * 1024u;
static_assert(kBlurScratchBytes >= FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE, "dilation scratch");
static_assert(kBlurScratchBytes >= 4u * FACE_SEG_MAX_GRID * FACE_SEG_MAX_GRID, "component scratch");

/* Components are found on cells of kSegCell mask pixels; the blur follows the mask itself. */
constexpr uint16_t kSegCell = 4u;
static_assert(FACE_SEG_MAX_SIZE / kSegCell <= FACE_SEG_MAX_GRID, "grid too small for the largest mask");
constexpr uint32_t kSegGridBytes = FACE_SEG_MAX_GRID * FACE_SEG_MAX_GRID;
constexpr uint32_t kSegMaskBytes = FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE;

enum class FrameState : uint8_t { kEmpty, kRaw, kSanitized, kSending };

static NSX_MEM_SRAM_BSS uint16_t g_frames[2][kFramePixels] __attribute__((aligned(32)));
static NSX_MEM_SRAM_BSS uint8_t g_blur_scratch[kBlurScratchBytes] __attribute__((aligned(16)));
static NSX_MEM_SRAM_BSS uint8_t g_seg_grid[kSegGridBytes] __attribute__((aligned(16)));
static NSX_MEM_SRAM_BSS uint8_t g_seg_mask[kSegMaskBytes] __attribute__((aligned(16)));
static FrameState g_state[2] = {FrameState::kEmpty, FrameState::kEmpty};
static uint32_t g_seq[2] = {0u, 0u};
static uint32_t g_next_seq = 1u;
static bool g_model_ok = false;
static nsxv_face_blur_config_t g_config = {};
static bool g_enabled = false;
/* Soft models output blur-weight logits on an (S/4) x (S/4) grid instead of S x S face logits. */
constexpr float kSoftLoRatio = 0.4f; /* weight ramps from hi * kSoftLoRatio up to hi (the face core) */
static bool g_soft = false;
static uint16_t g_soft_size = 0u;
static float g_out_scale = 0.0f;
static int32_t g_out_zero_point = 0;
static uint8_t g_soft_lut[256];
/* Input fusion: the model's first layer (a fast patch convolution) reads its patches straight from
 * the frame, so the S x S x 3 input tensor is never written. */
static bool g_fuse_ok = false;
static frame_input_map_t g_input_map;
static uint32_t g_dropped = 0u;
static uint32_t g_fallbacks = 0u;
static uint32_t g_inference_errors = 0u;

}  // namespace

/* Debug over SWD: 1 = after every fused inference, fill the input normally, run again and count
 * frames whose model output differs. */
extern "C" volatile uint32_t g_fb_fuse_verify = 0u;
extern "C" volatile uint32_t g_fb_fuse_checked = 0u;
extern "C" volatile uint32_t g_fb_fuse_mismatch = 0u;

#if NSX_FB_FAULT_INJECT
/* Fault injection for the privacy tests (test builds only):
 * bit 0 decode fails, bit 1 inference fails, bit 2 blur fails, bit 3 force
 * the drop fallback policy, bit 4 corrupt the model input (NaN-free, just
 * zeros) so the model sees nothing. Each processed frame clears nothing:
 * the host clears the word. */
extern "C" volatile uint32_t g_face_fault_inject = 0u;
#define FAULT(bit) ((g_face_fault_inject & (bit)) != 0u)
#else
#define FAULT(bit) (false)
#endif

namespace {

static uint32_t cycles() {
    if ((DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) == 0u ||
        (CoreDebug->DEMCR & CoreDebug_DEMCR_TRCENA_Msk) == 0u) {
        CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
        DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    }
    return DWT->CYCCNT;
}

static void say(char *why, size_t why_len, const char *text) {
    if (why != nullptr && why_len > 0u) {
        std::strncpy(why, text, why_len - 1u);
        why[why_len - 1u] = '\0';
    }
}

static bool valid_config(const nsxv_face_blur_config_t &c, char *why, size_t why_len) {
    if (c.enable > 1u) { say(why, why_len, "enable must be 0 or 1"); return false; }
    if (c.blur_mode > NSXV_FACE_BLUR_PIXELATE) { say(why, why_len, "bad blur mode"); return false; }
    if (c.fallback > NSXV_FACE_FALLBACK_DROP) { say(why, why_len, "bad fallback"); return false; }
    if (c.conservative > 1u) { say(why, why_len, "conservative must be 0 or 1"); return false; }
    if (!(c.score_threshold > 0.0f) || !(c.score_threshold < 1.0f)) {
        say(why, why_len, "score threshold must be in (0, 1)");
        return false;
    }
    if (!(c.nms_threshold > 0.0f) || !(c.nms_threshold <= 1.0f)) {
        say(why, why_len, "NMS threshold must be in (0, 1]");
        return false;
    }
    if (c.margin_pct > 200u) { say(why, why_len, "margin must be <= 200 %"); return false; }
    if (c.strength == 0u) { say(why, why_len, "strength must be > 0"); return false; }
    if (c.max_faces == 0u || c.max_faces > NSXV_FACE_MAX_FACES) {
        say(why, why_len, "max faces out of range");
        return false;
    }
    if (c.sigma_min_q4 == 0u) { say(why, why_len, "sigma_min must be > 0"); return false; }
    if (c.reserved[0] > 64u) { say(why, why_len, "mask dilation must be <= 64 px"); return false; }
    return true;
}

/* Weight LUT for the current config and model output quantization (soft models only). */
static bool build_soft_lut() {
    float hi = g_config.score_threshold;
    if (g_config.conservative != 0u) {
        hi *= 0.5f;
    }
    if (hi < 0.02f) {
        hi = 0.02f;
    }
    return face_seg_weight_lut(g_out_scale, g_out_zero_point, hi * kSoftLoRatio, hi, g_soft_lut) == 0;
}

static face_blur_config_t blur_config() {
    face_blur_config_t b;
    b.mode = g_config.blur_mode;
    b.strength = g_config.strength;
    b.sigma_min_q4 = g_config.sigma_min_q4;
    b.sigma_max = g_config.sigma_max;
    return b;
}

static bool full_frame_fallback(uint16_t *frame, FaceModeResult *result) {
    const face_blur_scratch_t scratch = {g_blur_scratch, kBlurScratchBytes};
    const face_blur_config_t cfg = blur_config();
    if (g_config.fallback == NSXV_FACE_FALLBACK_DROP || FAULT(8u)) {
        return false;
    }
    if (face_blur_full_frame(frame, kFrameW, kFrameH, &cfg, &scratch) != 0) {
        result->flags |= NSXV_FACE_FLAG_BLUR_FAILED;
        return false;
    }
    result->flags |= NSXV_FACE_FLAG_FALLBACK;
    result->face_count = 0u;
    ++g_fallbacks;
    return true;
}

}  // namespace

bool face_mode_enabled() {
    return g_enabled;
}

const nsxv_face_blur_config_t &face_mode_config() {
    return g_config;
}

nsxv_face_blur_config_t face_mode_default_config() {
    nsxv_face_blur_config_t c = {};
    c.enable = 1u;
    c.blur_mode = NSXV_FACE_BLUR_GAUSSIAN;
    c.fallback = NSXV_FACE_FALLBACK_FULL_BLUR;
    c.conservative = 0u;
    /* face_blur_soft256: blur weight 1 at p >= 0.35, ramping from p = 0.14 (training/face_softseg.py
     * sweep on WIDER val: fully blurred 0.683, half blurred 0.927 at 9.2 % blurred area). Binary
     * segmenters read it as the mask threshold. Strength 40 = sigma of the longer side / 6.4. */
    c.score_threshold = 0.35f;
    c.nms_threshold = 0.4f;
    c.margin_pct = 30u;
    c.strength = 40u;
    c.max_faces = NSXV_FACE_MAX_FACES;
    c.sigma_max = 40u;
    c.sigma_min_q4 = 32u;
    c.reserved[0] = 8u; /* mask dilation in frame pixels */
    return c;
}

bool face_mode_configure(const nsxv_face_blur_config_t &config, char *why, size_t why_len) {
    if (!valid_config(config, why, why_len)) {
        return false;
    }
    const nsxv_face_blur_config_t previous = g_config;
    g_config = config;
    if (g_model_ok && g_soft && !build_soft_lut()) {
        g_config = previous;
        say(why, why_len, "threshold out of range for this model");
        return false;
    }
    g_enabled = config.enable != 0u;
    face_mode_invalidate();
    return true;
}

bool face_mode_model_ok(const ModelRunner &runner, char *why, size_t why_len) {
    g_model_ok = false;
    if (!runner.loaded()) {
        say(why, why_len, "no model loaded");
        return false;
    }
    const ModelInput &in = runner.input();
    if (in.dtype != NSXV_DTYPE_INT8 || in.width != in.height || in.width == 0u ||
        in.width > FACE_SEG_MAX_SIZE || (in.channels != 1u && in.channels != 3u)) {
        say(why, why_len, "face model needs an int8 square [1,S,S,1|3] input, S <= 256");
        return false;
    }
    ModelOutput out;
    const bool shape_ok = runner.output_count() == 1u && runner.output(0u, &out) && out.dtype == NSXV_DTYPE_INT8 &&
                          out.rank == 4u && out.dims[0] == 1u && out.dims[3] == 1u && out.dims[1] == out.dims[2] &&
                          out.scale > 0.0f;
    const bool binary = shape_ok && out.dims[1] == in.width;
    const bool soft = shape_ok && (out.dims[1] * 4u == in.width || out.dims[1] * 2u == in.width) &&
                      out.dims[1] <= FACE_SEG_MAX_SIZE;
    if (!binary && !soft) {
        say(why, why_len, "face blur needs a face segmenter: one int8 [1,S,S,1], [1,S/2,S/2,1] or [1,S/4,S/4,1] output");
        return false;
    }
    g_soft = soft;
    g_soft_size = soft ? out.dims[1] : 0u;
    g_fuse_ok = in.channels == 3u && runner.input_feeds_only_first_conv();
    g_out_scale = out.scale;
    g_out_zero_point = out.zero_point;
    if (soft && !build_soft_lut()) {
        say(why, why_len, "face segmenter output quantization out of range");
        return false;
    }
    int32_t q_thr = 0;
    if (face_seg_q_threshold(0.5f, out.scale, out.zero_point, &q_thr) != 0) {
        say(why, why_len, "face segmenter output quantization out of range");
        return false;
    }
    g_model_ok = true;
    return true;
}

namespace {

/* Segmenter output -> dilated mask in g_seg_mask + component rectangles. False on a malformed
 * output or a post-processing error (the caller falls back). */
/* Soft output -> weight map in g_seg_mask + component rectangles grown by one grid cell, the
 * reach of the bilinear weight sampling. */
bool soft_regions(ModelRunner &runner, FaceModeResult *result) {
    ModelOutput out;
    const uint16_t g = g_soft_size;
    if (!runner.output(0u, &out) || out.dtype != NSXV_DTYPE_INT8 || out.rank != 4u || out.dims[1] != g ||
        out.dims[2] != g || out.dims[3] != 1u || out.data == nullptr || g == 0u || g > FACE_SEG_MAX_SIZE) {
        return false;
    }
    const int32_t set = face_seg_weights(static_cast<const int8_t *>(out.data), g, g_soft_lut, g_seg_mask);
    if (set < 0) {
        return false;
    }
    result->face_count = 0u;
    if (set == 0) {
        return true;
    }
    /* Components on cells of `cell` weights so the grid stays within FACE_SEG_MAX_GRID. */
    const uint16_t cell = static_cast<uint16_t>((g + FACE_SEG_MAX_GRID - 1u) / FACE_SEG_MAX_GRID);
    uint16_t grid_w = 0u;
    if (face_seg_build_grid(g_seg_mask, g, cell, g_seg_grid, kSegGridBytes, &grid_w) != 0) {
        return false;
    }
    uint16_t boxes[4u * FACE_MODE_MAX_REGIONS];
    const int n = face_seg_components(g_seg_grid, grid_w, FACE_MODE_MAX_REGIONS, boxes, g_blur_scratch,
                                      kBlurScratchBytes);
    if (n < 0) {
        return false;
    }
    const uint16_t cell_w = static_cast<uint16_t>((kFrameW + g - 1u) / g);
    const uint16_t cell_h = static_cast<uint16_t>((kFrameH + g - 1u) / g);
    uint32_t k = 0u;
    for (int i = 0; i < n; ++i) {
        face_rect_t r = face_seg_box_to_frame(&boxes[4 * i], g, cell, kFrameW, kFrameH);
        r.x1 = static_cast<uint16_t>(r.x1 > cell_w ? r.x1 - cell_w : 0u);
        r.y1 = static_cast<uint16_t>(r.y1 > cell_h ? r.y1 - cell_h : 0u);
        r.x2 = static_cast<uint16_t>(r.x2 + cell_w < kFrameW ? r.x2 + cell_w : kFrameW);
        r.y2 = static_cast<uint16_t>(r.y2 + cell_h < kFrameH ? r.y2 + cell_h : kFrameH);
        if (r.x2 > r.x1 && r.y2 > r.y1) {
            result->rects[k] = r;
            result->scores[k] = 255u;
            ++k;
        }
    }
    result->face_count = static_cast<uint8_t>(k);
    return true;
}

bool mask_regions(ModelRunner &runner, uint16_t size, FaceModeResult *result) {
    if (g_soft) {
        return soft_regions(runner, result);
    }
    ModelOutput out;
    if (!runner.output(0u, &out) || out.dtype != NSXV_DTYPE_INT8 || out.rank != 4u || out.dims[1] != size ||
        out.dims[2] != size || out.dims[3] != 1u || out.data == nullptr || size > FACE_SEG_MAX_SIZE) {
        return false;
    }
    const bool conservative = g_config.conservative != 0u;
    float thr = conservative ? g_config.score_threshold * 0.5f : g_config.score_threshold;
    if (thr < 0.02f) {
        thr = 0.02f;
    }
    int32_t q_thr = 0;
    if (face_seg_q_threshold(thr, out.scale, out.zero_point, &q_thr) != 0) {
        return false;
    }
    const int32_t set = face_seg_mask(static_cast<const int8_t *>(out.data), size, q_thr, g_seg_mask);
    if (set < 0) {
        return false;
    }
    result->face_count = 0u;
    if (set == 0) {
        return true;
    }
    const uint16_t dilate_px = static_cast<uint16_t>(g_config.reserved[0] + (conservative ? 4u : 0u));
    uint16_t spans[FACE_SEG_MAX_SPANS];
    const int ry = face_seg_spans(dilate_px, size, kFrameW, kFrameH, spans, FACE_SEG_MAX_SPANS);
    if (ry < 0 || face_seg_dilate(g_seg_mask, size, spans, ry, g_blur_scratch, kBlurScratchBytes) != 0) {
        return false;
    }
    uint16_t grid_w = 0u;
    if (face_seg_build_grid(g_seg_mask, size, kSegCell, g_seg_grid, kSegGridBytes, &grid_w) != 0) {
        return false;
    }
    uint16_t boxes[4u * FACE_MODE_MAX_REGIONS];
    const int n = face_seg_components(g_seg_grid, grid_w, FACE_MODE_MAX_REGIONS, boxes, g_blur_scratch,
                                      kBlurScratchBytes);
    if (n < 0) {
        return false;
    }
    uint32_t k = 0u;
    for (int i = 0; i < n; ++i) {
        const face_rect_t r = face_seg_box_to_frame(&boxes[4 * i], size, kSegCell, kFrameW, kFrameH);
        if (r.x2 > r.x1 && r.y2 > r.y1) {
            result->rects[k] = r;
            result->scores[k] = 255u;
            ++k;
        }
    }
    result->face_count = static_cast<uint8_t>(k);
    return true;
}

/* Picks the buffer for the next frame: never one being sent. An unclaimed sanitized frame is
 * overwritten only when nothing else is free (the newer frame wins). */
int pick_slot() {
    int slot = -1;
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] == FrameState::kEmpty || g_state[i] == FrameState::kRaw) {
            return i;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] == FrameState::kSanitized && (slot < 0 || g_seq[i] < g_seq[slot])) {
            slot = i;
        }
    }
    return slot;
}

int gather_input_patch(void *ctx, int32_t oy, int32_t ox, int32_t kh, int32_t kw, int8_t *dst) {
    if (oy < 0 || ox < 0 || kh <= 0 || kw <= 0) {
        return -1;
    }
    return frame_input_patch_i8(static_cast<const frame_input_map_t *>(ctx), static_cast<uint32_t>(oy),
                                static_cast<uint32_t>(ox), static_cast<uint32_t>(kh), static_cast<uint32_t>(kw), dst);
}

bool fill_input(const uint16_t *frame, const ModelInput &in, const int8_t *lut) {
    return frame_to_input_i8(frame, kFrameW, kFrameH, in.width, in.channels, lut, static_cast<int8_t *>(in.data),
                             in.bytes) == 0;
}

}  // namespace

bool face_mode_process(const uint8_t *jpeg, uint32_t jpeg_bytes, ModelRunner &runner,
                       const InputNormalization &normalization, FaceInvokeFn invoke,
                       FaceModeResult *result) {
    if (result == nullptr) {
        return false;
    }
    std::memset(result, 0, sizeof(*result));
    const int slot = pick_slot();
    if (jpeg == nullptr || jpeg_bytes == 0u || invoke == nullptr || !g_enabled || slot < 0) {
        result->flags |= NSXV_FACE_FLAG_DROPPED;
        ++g_dropped;
        return false;
    }
    if (g_state[slot] == FrameState::kSanitized) {
        ++g_dropped; /* the older, never-sent sanitized frame is replaced */
    }
    g_state[slot] = FrameState::kRaw;
    uint16_t *frame = g_frames[slot];
    FaceModeTimings &t = result->timings;
    uint32_t mark = cycles();
    if (FAULT(1u) || !preprocess_jpeg_to_frame(jpeg, jpeg_bytes, frame, kFrameW, kFrameH)) {
        g_state[slot] = FrameState::kEmpty;
        result->flags |= NSXV_FACE_FLAG_DECODE_FAILED | NSXV_FACE_FLAG_DROPPED;
        ++g_dropped;
        return false;
    }
    t.decode_us = nsxv_cycles_to_us(cycles() - mark);

    /* Model input: the whole frame stretched to S x S (same arithmetic as the Python evaluation). */
    mark = cycles();
    const ModelInput &in = runner.input();
    int8_t lut[256];
    const bool lut_ok = g_model_ok && runner.loaded() && preprocess_build_lut_i8(in, normalization, lut) &&
                        in.width == in.height;
    const bool fused = lut_ok && g_fuse_ok && !FAULT(16u) &&
                       frame_input_map_init(&g_input_map, frame, kFrameW, kFrameH, in.width, lut) == 0 &&
                       fast_conv_bind_input(in.data, gather_input_patch, &g_input_map);
    const bool prepared = fused || (lut_ok && fill_input(frame, in, lut));
    t.preprocess_us = nsxv_cycles_to_us(cycles() - mark);

    bool ok = false;
    if (prepared && FAULT(16u)) {
        std::memset(in.data, 0, in.bytes);
    }
    if (prepared && !FAULT(2u)) {
        ok = invoke(&t.inference_us);
    }
    if (fused && !fast_conv_unbind_input()) {
        /* The patches were not taken from the frame: the model read an unfilled input tensor. Fill
         * it, run again, and stop fusing for this model. */
        g_fuse_ok = false;
        ok = ok && fill_input(frame, in, lut) && invoke(&t.inference_us);
    } else if (fused && ok && g_fb_fuse_verify != 0u) {
        ModelOutput o;
        static NSX_MEM_SRAM_BSS int8_t fused_out[128u * 128u];
        if (runner.output(0u, &o) && o.bytes <= sizeof(fused_out)) {
            std::memcpy(fused_out, o.data, o.bytes);
            uint32_t unused_us = 0u;
            if (fill_input(frame, in, lut) && invoke(&unused_us) && runner.output(0u, &o)) {
                g_fb_fuse_checked = g_fb_fuse_checked + 1u;
                if (std::memcmp(fused_out, o.data, o.bytes) != 0) {
                    g_fb_fuse_mismatch = g_fb_fuse_mismatch + 1u;
                }
            }
        }
    }
    mark = cycles();
    if (ok) {
        ok = mask_regions(runner, in.width, result);
    }
    t.postprocess_us = nsxv_cycles_to_us(cycles() - mark);

    mark = cycles();
    bool sanitized = false;
    if (ok) {
        const face_blur_scratch_t scratch = {g_blur_scratch, kBlurScratchBytes};
        const face_blur_config_t bcfg = blur_config();
        int rc = 0;
        if (FAULT(4u)) {
            rc = FACE_BLUR_ESCRATCH;
        } else {
            const face_blur_gate_t gate = {g_seg_mask, g_soft ? g_soft_size : in.width, kFrameW, kFrameH,
                                           static_cast<uint8_t>(g_soft ? 1u : 0u)};
            for (uint32_t i = 0u; i < result->face_count && rc == 0; ++i) {
                rc = face_blur_rect_gated(frame, kFrameW, kFrameH, &result->rects[i],
                                          face_blur_sigma_q4(&bcfg, &result->rects[i]),
                                          static_cast<face_blur_mode_t>(bcfg.mode), &scratch, &gate);
            }
        }
        if (rc == 0) {
            sanitized = true;
        } else {
            result->flags |= NSXV_FACE_FLAG_BLUR_FAILED;
            sanitized = full_frame_fallback(frame, result);
        }
    } else {
        result->flags |= NSXV_FACE_FLAG_INFERENCE_FAILED;
        ++g_inference_errors;
        sanitized = full_frame_fallback(frame, result);
    }
    t.blur_us = nsxv_cycles_to_us(cycles() - mark);
    if (!sanitized) {
        g_state[slot] = FrameState::kEmpty;
        result->flags |= NSXV_FACE_FLAG_DROPPED;
        ++g_dropped;
        return false;
    }
    g_state[slot] = FrameState::kSanitized;
    g_seq[slot] = g_next_seq++;
    result->flags |= NSXV_FACE_FLAG_SANITIZED;
    return true;
}

const uint16_t *face_mode_claim_send(int *slot) {
    int best = -1;
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] == FrameState::kSanitized && (best < 0 || g_seq[i] > g_seq[best])) {
            best = i;
        }
    }
    if (best < 0) {
        return nullptr;
    }
    g_state[best] = FrameState::kSending;
    if (slot != nullptr) {
        *slot = best;
    }
    return g_frames[best];
}

void face_mode_release(int slot) {
    if (slot >= 0 && slot < 2 && g_state[slot] == FrameState::kSending) {
        g_state[slot] = FrameState::kEmpty;
    }
}

void face_mode_invalidate() {
    for (int i = 0; i < 2; ++i) {
        if (g_state[i] != FrameState::kSending) {
            g_state[i] = FrameState::kEmpty;
        }
    }
}

uint32_t face_mode_dropped() { return g_dropped; }
uint32_t face_mode_fallbacks() { return g_fallbacks; }
uint32_t face_mode_inference_errors() { return g_inference_errors; }
