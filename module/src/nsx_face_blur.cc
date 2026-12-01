#include "nsx_face_blur.h"

#include <cstring>

#include "am_mcu_apollo.h"
#include "camera_port.h"
#include "cpu_clock.h"
#include "crc32.h"
#include "dct_mode.h"
#include "face_mode.h"
#include "model_runner.h"
#include "nsx_core.h"
#include "nsx_mem.h"
#include "preprocess.h"

#if !defined(NSX_FB_MODEL_SIZE) || !defined(NSX_FB_MODEL_CRC32)
#error "NSX_FB_MODEL_SIZE / NSX_FB_MODEL_CRC32 (the compiled model's constant weights) come from the module's CMakeLists.txt"
#endif
#ifndef NSX_FB_DCT
#define NSX_FB_DCT 0
#endif

/* Profiling, read over SWD by tools/profile.py: running sums since boot (difference two reads). */
constexpr uint32_t kProfileOps = 32u;
struct FbProfile {
    uint32_t frames;
    uint32_t op_count;          /* ops in the last invoke */
    uint64_t capture_wait_us;   /* waiting for the camera's next frame */
    uint64_t transfer_us;       /* last frame: SPI wire time of its camera batch (DMA, overlaps other work) */
    uint64_t decode_us;         /* JPEG -> 320x240 RGB565, or entropy decode to coefficients (DCT builds) */
    uint64_t preprocess_us;     /* frame or coefficients -> model input */
    uint64_t inference_us;      /* invoke, including the op-boundary hook */
    uint64_t postprocess_us;    /* weights / mask, grid, components */
    uint64_t blur_us;
    uint64_t encode_us;         /* DCT builds: entropy re-encode */
    uint64_t process_us;        /* decode through blur (and re-encode) */
    uint64_t hook_cycles;       /* op-boundary hook (camera service + caller idle) inside invokes */
    uint64_t op_cycles[kProfileOps];
};
extern "C" volatile FbProfile g_fb_profile;
volatile FbProfile g_fb_profile = {};

namespace {

constexpr uint32_t kCameraFailuresBeforeRecover = 3u;
constexpr InputNormalization kNormalization = {1.0f / 255.0f, 0.0f};

void (*g_idle)(void) = nullptr;
bool g_initialized = false;
bool g_camera_ready = false;
uint32_t g_frames = 0u;
uint32_t g_camera_errors = 0u;
uint32_t g_consecutive_camera_errors = 0u;

NSX_MEM_SRAM_BSS uint8_t g_jpeg[NSXV_JPEG_MAX_BYTES] __attribute__((aligned(32)));

void service() {
    if (g_camera_ready) {
        camera_port_service();
    }
    if (g_idle != nullptr) {
        g_idle();
    }
}

void idle_only() {
    if (g_idle != nullptr) {
        g_idle();
    }
}

uint32_t cycles();

class OpBoundaryHook final : public OpHook {
public:
    void op_begin() override {
        const uint32_t entered = cycles();
        service();
        op_start_ = cycles();
        g_fb_profile.hook_cycles = g_fb_profile.hook_cycles + (op_start_ - entered);
    }
    void op_end() override {
        if (op_index_ < kProfileOps) {
            g_fb_profile.op_cycles[op_index_] = g_fb_profile.op_cycles[op_index_] + (cycles() - op_start_);
        }
        ++op_index_;
    }
    void begin_invoke() { op_index_ = 0u; }
    uint32_t ops() const { return op_index_; }

private:
    uint32_t op_index_ = 0u;
    uint32_t op_start_ = 0u;
};
OpBoundaryHook g_hook;

ModelRunner g_runner(&g_hook);

uint32_t cycles() {
    if ((DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) == 0u ||
        (CoreDebug->DEMCR & CoreDebug_DEMCR_TRCENA_Msk) == 0u) {
        CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
        DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    }
    return DWT->CYCCNT;
}

bool invoke_model(uint32_t *inference_us) {
    g_hook.begin_invoke();
    const uint32_t start = cycles();
    const bool ok = g_runner.invoke() == ModelStatus::kOk;
    g_fb_profile.op_count = g_hook.ops();
    if (inference_us != nullptr) {
        *inference_us = nsxv_cycles_to_us(cycles() - start);
    }
    return ok;
}

}  // namespace

extern "C" nsx_fb_status_t nsx_face_blur_default_config(nsx_fb_config_t *config) {
    if (config == nullptr) {
        return NSX_FB_E_ARG;
    }
    const nsxv_face_blur_config_t d = face_mode_default_config();
#if NSX_FB_DCT
    config->score_threshold = kDctDefaultThreshold;
#else
    config->score_threshold = d.score_threshold;
#endif
    config->dilate_px = d.reserved[0];
    config->strength = d.strength;
    config->drop_on_failure = false;
    return NSX_FB_OK;
}

extern "C" nsx_fb_status_t nsx_face_blur_init(const nsx_fb_config_t *config) {
    if (config == nullptr) {
        return NSX_FB_E_ARG;
    }
    if (g_initialized) {
        return NSX_FB_E_STATE;
    }
    nsxv_face_blur_config_t c = face_mode_default_config();
    c.score_threshold = config->score_threshold;
    c.reserved[0] = config->dilate_px;
    c.strength = config->strength;
    c.fallback = config->drop_on_failure ? NSXV_FACE_FALLBACK_DROP : NSXV_FACE_FALLBACK_FULL_BLUR;
    char why[96] = {};
#if NSX_FB_DCT
    if (!dct_mode_configure(c.score_threshold, c.strength, config->drop_on_failure, why, sizeof(why))) {
#else
    if (!face_mode_configure(c, why, sizeof(why))) {
#endif
        nsx_printf("face blur config rejected: %s\r\n", why);
        return NSX_FB_E_ARG;
    }
    if (g_runner.load() != ModelStatus::kOk) {
        nsx_printf("face blur: model load failed: %s\r\n", g_runner.last_error());
        return NSX_FB_E_MODEL;
    }
    uint32_t weight_bytes = 0u;
    uint32_t weight_crc = 0u;
    if (!g_runner.weights_crc(&weight_bytes, &weight_crc) || weight_bytes != NSX_FB_MODEL_SIZE ||
        weight_crc != NSX_FB_MODEL_CRC32) {
        nsx_printf("face blur: model weights failed their CRC check\r\n");
        g_runner.unload();
        return NSX_FB_E_MODEL;
    }
#if NSX_FB_SELFTEST
    if (!g_runner.self_test()) {
        nsx_printf("face blur: %s\r\n", g_runner.last_error());
        g_runner.unload();
        return NSX_FB_E_MODEL;
    }
    nsx_printf("face blur: model self-test passed\r\n");
#endif
#if NSX_FB_DCT
    if (!dct_mode_model_ok(g_runner, why, sizeof(why))) {
#else
    if (!face_mode_model_ok(g_runner, why, sizeof(why))) {
#endif
        nsx_printf("face blur: model rejected: %s\r\n", why);
        g_runner.unload();
        return NSX_FB_E_MODEL;
    }
    preprocess_set_background_hook(service);
    g_initialized = true;
    return NSX_FB_OK;
}

extern "C" nsx_fb_status_t nsx_face_blur_camera_start(void) {
    g_camera_ready = false;
    if (camera_port_init() != 0u) {
        return NSX_FB_E_CAMERA;
    }
    g_consecutive_camera_errors = 0u;
    g_camera_ready = true;
    return NSX_FB_OK;
}

extern "C" bool nsx_face_blur_camera_ready(void) {
    return g_camera_ready;
}

extern "C" nsx_fb_status_t nsx_face_blur_process(const uint8_t *jpeg, uint32_t jpeg_bytes, nsx_fb_frame_t *out) {
    if (out == nullptr) {
        return NSX_FB_E_ARG;
    }
    std::memset(out, 0, sizeof(*out));
    out->slot_ = -1;
    if (jpeg == nullptr || jpeg_bytes == 0u || jpeg_bytes > NSXV_JPEG_MAX_BYTES) {
        return NSX_FB_E_ARG;
    }
    if (!g_initialized) {
        return NSX_FB_E_STATE;
    }
    const uint32_t start = cycles();
#if NSX_FB_DCT
    DctModeResult result;
    if (!dct_mode_process(jpeg, jpeg_bytes, g_runner, invoke_model, &result)) {
        return NSX_FB_E_DROPPED;
    }
    int slot = -1;
    uint32_t out_bytes = 0u;
    const uint8_t *out_jpeg = dct_mode_claim_send(&slot, &out_bytes);
    if (out_jpeg == nullptr) {
        return NSX_FB_E_DROPPED;
    }
    out->jpeg = out_jpeg;
    out->jpeg_bytes = out_bytes;
    out->regions = result.regions;
    out->flags = NSX_FB_FLAG_SANITIZED | NSX_FB_FLAG_JPEG;
    out->encode_us = result.timings.encode_us;
#else
    FaceModeResult result;
    if (!face_mode_process(jpeg, jpeg_bytes, g_runner, kNormalization, invoke_model, &result)) {
        return NSX_FB_E_DROPPED;
    }
    int slot = -1;
    const uint16_t *pixels = face_mode_claim_send(&slot);
    if (pixels == nullptr) {
        return NSX_FB_E_DROPPED;
    }
    out->pixels = pixels;
    out->regions = result.face_count;
    out->flags = NSX_FB_FLAG_SANITIZED;
#endif
    out->width = NSX_FB_FRAME_WIDTH;
    out->height = NSX_FB_FRAME_HEIGHT;
    if ((result.flags & NSXV_FACE_FLAG_FALLBACK) != 0u) {
        out->flags |= NSX_FB_FLAG_FALLBACK;
    }
    out->decode_us = result.timings.decode_us;
    out->inference_us = result.timings.inference_us;
    out->blur_us = result.timings.blur_us;
    out->preprocess_us = result.timings.preprocess_us;
    out->postprocess_us = result.timings.postprocess_us;
    out->total_us = nsxv_cycles_to_us(cycles() - start);
    out->slot_ = slot;
    ++g_frames;
    volatile FbProfile &p = g_fb_profile;
    p.decode_us = p.decode_us + result.timings.decode_us;
    p.preprocess_us = p.preprocess_us + result.timings.preprocess_us;
    p.inference_us = p.inference_us + result.timings.inference_us;
    p.postprocess_us = p.postprocess_us + result.timings.postprocess_us;
    p.blur_us = p.blur_us + result.timings.blur_us;
#if NSX_FB_DCT
    p.encode_us = p.encode_us + result.timings.encode_us;
#endif
    p.process_us = p.process_us + out->total_us;
    p.frames = p.frames + 1u;
    return NSX_FB_OK;
}

extern "C" nsx_fb_status_t nsx_face_blur_next(nsx_fb_frame_t *out) {
    if (out == nullptr) {
        return NSX_FB_E_ARG;
    }
    std::memset(out, 0, sizeof(*out));
    out->slot_ = -1;
    if (!g_initialized) {
        return NSX_FB_E_STATE;
    }
    if (!g_camera_ready) {
        return NSX_FB_E_CAMERA;
    }
    uint32_t bytes = 0u;
    uint32_t capture_us = 0u;
    uint32_t transfer_us = 0u;
    const uint32_t status =
        camera_port_capture_jpeg(g_jpeg, sizeof(g_jpeg), &bytes, &capture_us, &transfer_us, idle_only, nullptr);
    if (status != 0u) {
        ++g_camera_errors;
        if (++g_consecutive_camera_errors >= kCameraFailuresBeforeRecover) {
            g_consecutive_camera_errors = 0u;
            g_camera_ready = camera_port_recover() == 0u;
        }
        return NSX_FB_E_CAMERA;
    }
    g_consecutive_camera_errors = 0u;
    const nsx_fb_status_t rc = nsx_face_blur_process(g_jpeg, bytes, out);
    if (rc == NSX_FB_OK) {
        out->capture_wait_us = capture_us;
        out->camera_transfer_us = transfer_us;
        out->camera_age_us = camera_port_last_frame_age_us();
        g_fb_profile.capture_wait_us = g_fb_profile.capture_wait_us + capture_us;
        g_fb_profile.transfer_us = transfer_us;
    }
    return rc;
}

extern "C" nsx_fb_status_t nsx_face_blur_release(nsx_fb_frame_t *frame) {
    if (frame == nullptr || (frame->pixels == nullptr && frame->jpeg == nullptr) || frame->slot_ < 0) {
        return NSX_FB_E_ARG;
    }
#if NSX_FB_DCT
    dct_mode_release(frame->slot_);
#else
    face_mode_release(frame->slot_);
#endif
    frame->pixels = nullptr;
    frame->jpeg = nullptr;
    frame->jpeg_bytes = 0u;
    frame->slot_ = -1;
    return NSX_FB_OK;
}

extern "C" nsx_fb_status_t nsx_face_blur_downsample_half(const uint16_t *src, uint16_t width, uint16_t height,
                                                         uint16_t *dst, uint32_t dst_pixels) {
    if (src == nullptr || dst == nullptr || width < 2u || height < 2u || (width & 1u) != 0u ||
        (height & 1u) != 0u) {
        return NSX_FB_E_ARG;
    }
    const uint16_t out_w = width / 2u;
    const uint16_t out_h = height / 2u;
    if (dst_pixels < static_cast<uint32_t>(out_w) * out_h) {
        return NSX_FB_E_ARG;
    }
    const uint16_t *src_end = src + static_cast<uint32_t>(width) * height;
    const uint16_t *dst_end = dst + static_cast<uint32_t>(out_w) * out_h;
    if (src < dst_end && dst < src_end) {
        return NSX_FB_E_ARG;
    }
    for (uint16_t y = 0u; y < out_h; ++y) {
        const uint16_t *a = src + static_cast<uint32_t>(y) * 2u * width;
        const uint16_t *b = a + width;
        for (uint16_t x = 0u; x < out_w; ++x) {
            const uint32_t p[4] = {a[2u * x], a[2u * x + 1u], b[2u * x], b[2u * x + 1u]};
            uint32_t r = 2u, g = 2u, bl = 2u;
            for (uint32_t v : p) {
                r += v >> 11;
                g += (v >> 5) & 0x3Fu;
                bl += v & 0x1Fu;
            }
            *dst++ = static_cast<uint16_t>(((r >> 2) << 11) | ((g >> 2) << 5) | (bl >> 2));
        }
    }
    return NSX_FB_OK;
}

extern "C" void nsx_face_blur_set_idle(void (*idle)(void)) {
    g_idle = idle;
}

extern "C" void nsx_face_blur_set_stage_hook(void (*hook)(uint8_t stage)) {
#if NSX_FB_DCT
    dct_mode_set_stage_hook(hook);
#else
    (void)hook;
#endif
}

extern "C" nsx_fb_status_t nsx_face_blur_stats(nsx_fb_stats_t *stats) {
    if (stats == nullptr) {
        return NSX_FB_E_ARG;
    }
    stats->frames = g_frames;
#if NSX_FB_DCT
    stats->dropped = dct_mode_dropped();
    stats->fallbacks = dct_mode_fallbacks();
    stats->inference_errors = dct_mode_inference_errors();
#else
    stats->dropped = face_mode_dropped();
    stats->fallbacks = face_mode_fallbacks();
    stats->inference_errors = face_mode_inference_errors();
#endif
    stats->camera_errors = g_camera_errors;
    stats->arena_used_bytes = g_runner.arena_used();
    stats->camera_bus_hz = camera_port_bus_hz();
    stats->camera_init_stage = camera_port_init_stage();
    return NSX_FB_OK;
}

extern "C" uint32_t nsx_face_blur_crc32(const void *data, uint32_t bytes) {
    return nsxv_crc32(data, bytes);
}

extern "C" uint32_t nsx_face_blur_now_us(void) {
    static uint32_t last = 0u;
    static uint32_t us = 0u;
    static uint32_t remainder = 0u;
    const uint32_t now = cycles();
    const uint32_t elapsed = now - last;
    last = now;
    remainder += elapsed % NSXV_CYCLES_PER_US;
    us += elapsed / NSXV_CYCLES_PER_US + remainder / NSXV_CYCLES_PER_US;
    remainder %= NSXV_CYCLES_PER_US;
    return us;
}
