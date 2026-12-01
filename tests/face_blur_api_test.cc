/*
 * Host tests of the public API and the fail-closed pipeline: nsx_face_blur.cc,
 * face_mode.cc and the blur/seg code run for real; the HAL, camera, JPEG
 * decoder and model runner are stubbed so every failure can be forced.
 */
#include <cstdio>
#include <cstring>
#include <vector>

#include "camera_port.h"
#include "crc32.h"
#include "fast_conv.h"
#include "am_mcu_apollo.h"
#include "model_runner.h"
#include "nsx_face_blur.h"
#include "preprocess.h"

dwt_stub_t g_dwt_stub = {1u, 0u};
coredebug_stub_t g_coredebug_stub = {1u};
extern "C" volatile uint32_t g_face_fault_inject;

static int g_failures;
#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

ModelStatus g_stub_load_status = ModelStatus::kOk;
ModelStatus g_stub_invoke_status = ModelStatus::kOk;
int8_t g_stub_output_value = -128;
int g_stub_output_face = 0;
uint16_t g_stub_size = 192u;
uint16_t g_stub_out = 192u;
bool g_stub_feeds_first_conv = false;
int g_stub_invokes = 0;
bool g_stub_no_input_tensor = false;

/* fast_conv binding stub: "used" says whether the fused layer took its patches from the frame. */
static int g_binds = 0;
static bool g_stub_patch_used = true;
static FastConvGather g_bound_gather = nullptr;
static void *g_bound_ctx = nullptr;
bool fast_conv_bind_input(const void *input, FastConvGather gather, void *ctx) {
    CHECK((input != nullptr || g_stub_no_input_tensor) && gather != nullptr && ctx != nullptr);
    ++g_binds;
    g_bound_gather = gather;
    g_bound_ctx = ctx;
    return true;
}
bool fast_conv_unbind_input() {
    if (g_stub_patch_used && g_bound_gather != nullptr) {
        int8_t patch[8 * 8 * 3];
        CHECK(g_bound_gather(g_bound_ctx, 0, 0, 8, 8, patch) == 0);
        CHECK(g_bound_gather(g_bound_ctx, -1, 0, 8, 8, patch) != 0);
    }
    g_bound_gather = nullptr;
    return g_stub_patch_used;
} /* output side: g_stub_size (binary) or g_stub_size / 4 (soft) */
static int8_t g_input[192 * 192 * 3];
static int8_t g_output[192 * 192];

ModelStatus ModelRunner::load() {
    if (g_stub_load_status != ModelStatus::kOk) {
        return g_stub_load_status;
    }
    input_ = {g_stub_size, g_stub_size, 3u, NSXV_DTYPE_INT8, 1.0f / 255.0f, -128, g_input, sizeof(g_input)};
    loaded_ = true;
    return ModelStatus::kOk;
}
ModelStatus ModelRunner::invoke() {
    ++g_stub_invokes;
    if (g_stub_invoke_status != ModelStatus::kOk) {
        return g_stub_invoke_status;
    }
    std::memset(g_output, g_stub_output_value, sizeof(g_output));
    if (g_stub_output_face != 0) {
        const int lo = g_stub_out * 70 / 192, hi = g_stub_out * 120 / 192;
        for (int y = lo; y < hi; ++y) {
            std::memset(g_output + y * g_stub_out + lo, 127, static_cast<size_t>(hi - lo));
        }
    }
    return ModelStatus::kOk;
}
bool ModelRunner::output(uint32_t index, ModelOutput *out) const {
    if (index != 0u || out == nullptr || !loaded_) {
        return false;
    }
    *out = {NSXV_DTYPE_INT8, 4u, {1u, g_stub_out, g_stub_out, 1u}, 0.1379f, 53,
            static_cast<uint32_t>(g_stub_out) * g_stub_out, g_output};
    return true;
}

/* Model weights: 16 bytes, whose size and CRC tests/run.sh passes on the build line. */
bool g_stub_weights_ok = true;
static const uint8_t kWeights[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
bool ModelRunner::weights_crc(uint32_t *bytes, uint32_t *crc) const {
    if (bytes == nullptr || crc == nullptr || !loaded_ || !g_stub_weights_ok) {
        return false;
    }
    *bytes = sizeof(kWeights);
    *crc = nsxv_crc32(kWeights, sizeof(kWeights));
    return true;
}

/* JPEG stub: a recognizable raw image, or a forced decode failure. */
static bool g_decode_ok = true;
static const uint16_t kRaw = 0xF81Fu;
bool preprocess_jpeg_to_frame(const uint8_t *, uint32_t, uint16_t *frame, uint16_t w, uint16_t h) {
    if (!g_decode_ok) {
        return false;
    }
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            frame[y * w + x] = ((x ^ y) & 4u) != 0u ? kRaw : 0x07E0u;
        }
    }
    return true;
}
bool preprocess_build_lut_i8(const ModelInput &, const InputNormalization &, int8_t *lut) {
    for (int i = 0; i < 256; ++i) {
        lut[i] = static_cast<int8_t>(i - 128);
    }
    return true;
}
void preprocess_set_background_hook(void (*)(void)) {}

/* Camera stub. */
static uint32_t g_cam_init = 0u, g_cam_capture = 0u, g_cam_recover = 0u, g_recover_calls = 0u;
extern "C" {
uint32_t camera_port_init(void) { return g_cam_init; }
uint32_t camera_port_recover(void) { ++g_recover_calls; return g_cam_recover; }
uint32_t camera_port_bus_hz(void) { return 6000000u; }
uint8_t camera_port_init_stage(void) { return 6u; }
void camera_port_service(void) {}
uint32_t camera_port_last_frame_age_us(void) { return 0u; }
uint32_t camera_port_capture_jpeg(uint8_t *b, uint32_t c, uint32_t *n, uint32_t *, uint32_t *, camera_port_idle_cb_t,
                                  camera_port_progress_cb_t) {
    if (g_cam_capture != 0u) {
        return g_cam_capture;
    }
    CHECK(c >= 4u);
    b[0] = 0xFF;
    *n = 4u;
    return 0u;
}
}

static const uint8_t kJpeg[8] = {0xFF, 0xD8, 0xFF, 0xD9};

static bool frame_is_raw(const nsx_fb_frame_t &f) {
    uint32_t same = 0u;
    const uint32_t n = static_cast<uint32_t>(f.width) * f.height;
    for (uint32_t y = 0; y < f.height; ++y) {
        for (uint32_t x = 0; x < f.width; ++x) {
            if (f.pixels[y * f.width + x] == (((x ^ y) & 4u) != 0u ? kRaw : 0x07E0u)) {
                ++same;
            }
        }
    }
    return same * 100u >= n * 50u;
}

static void test_before_init() {
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_E_STATE);
    CHECK(f.pixels == nullptr);
    CHECK(nsx_face_blur_next(&f) == NSX_FB_E_STATE);
    CHECK(nsx_face_blur_init(nullptr) == NSX_FB_E_ARG);
}

static void test_bad_config() {
    nsx_fb_config_t c;
    CHECK(nsx_face_blur_default_config(nullptr) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_default_config(&c) == NSX_FB_OK);
    nsx_fb_config_t bad = c;
    bad.score_threshold = 0.0f;
    CHECK(nsx_face_blur_init(&bad) == NSX_FB_E_ARG);
    bad = c;
    bad.score_threshold = 1.0f;
    CHECK(nsx_face_blur_init(&bad) == NSX_FB_E_ARG);
    bad = c;
    bad.dilate_px = 65u;
    CHECK(nsx_face_blur_init(&bad) == NSX_FB_E_ARG);
    bad = c;
    bad.strength = 0u;
    CHECK(nsx_face_blur_init(&bad) == NSX_FB_E_ARG);
}

static void test_model_load_failure_stays_closed() {
    nsx_fb_config_t c;
    nsx_face_blur_default_config(&c);
    g_stub_load_status = ModelStatus::kArena;
    CHECK(nsx_face_blur_init(&c) == NSX_FB_E_MODEL);
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_E_STATE);
    g_stub_load_status = ModelStatus::kOk;
}

static void test_unreadable_weights_stay_closed() {
    nsx_fb_config_t c;
    nsx_face_blur_default_config(&c);
    g_stub_weights_ok = false;
    CHECK(nsx_face_blur_init(&c) == NSX_FB_E_MODEL);
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_E_STATE);
    g_stub_weights_ok = true;
}

static void init_ok() {
    nsx_fb_config_t c;
    nsx_face_blur_default_config(&c);
    CHECK(nsx_face_blur_init(&c) == NSX_FB_OK);
    CHECK(nsx_face_blur_init(&c) == NSX_FB_E_STATE);
}

static void test_arguments() {
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(nullptr, 4u, &f) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_process(kJpeg, 0u, &f) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_process(kJpeg, NSXV_JPEG_MAX_BYTES + 1u, &f) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), nullptr) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_release(nullptr) == NSX_FB_E_ARG);
    std::memset(&f, 0, sizeof(f));
    f.slot_ = -1;
    CHECK(nsx_face_blur_release(&f) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_stats(nullptr) == NSX_FB_E_ARG);
}

static void test_no_face_passes_scene_through() {
    g_stub_output_face = 0;
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(f.pixels != nullptr && f.width == 320u && f.height == 240u);
    CHECK(f.regions == 0u && f.flags == NSX_FB_FLAG_SANITIZED);
    CHECK(nsx_face_blur_release(&f) == NSX_FB_OK);
    CHECK(f.pixels == nullptr);
    CHECK(nsx_face_blur_release(&f) == NSX_FB_E_ARG);
}

static void test_face_is_blurred() {
    g_stub_output_face = 1;
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(f.regions == 1u);
    uint32_t changed = 0u;
    for (uint32_t y = 100; y < 140; ++y) {
        for (uint32_t x = 140; x < 180; ++x) {
            changed += f.pixels[y * 320 + x] != (((x ^ y) & 4u) != 0u ? kRaw : 0x07E0u);
        }
    }
    CHECK(changed > 1200u);
    CHECK(f.pixels[0] == 0x07E0u);
    nsx_face_blur_release(&f);
    g_stub_output_face = 0;
}

static void test_inference_failure_blurs_whole_frame() {
    g_stub_invoke_status = ModelStatus::kInvoke;
    nsx_fb_stats_t before, after;
    nsx_face_blur_stats(&before);
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK((f.flags & NSX_FB_FLAG_FALLBACK) != 0u);
    CHECK(!frame_is_raw(f));
    nsx_face_blur_stats(&after);
    CHECK(after.inference_errors == before.inference_errors + 1u);
    CHECK(after.fallbacks == before.fallbacks + 1u);
    nsx_face_blur_release(&f);
    g_stub_invoke_status = ModelStatus::kOk;
}

static void test_blur_failure_never_emits_raw() {
    g_face_fault_inject = 4u;
    g_stub_output_face = 1;
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK((f.flags & NSX_FB_FLAG_FALLBACK) != 0u);
    CHECK(!frame_is_raw(f));
    nsx_face_blur_release(&f);
    g_face_fault_inject = 0u;
    g_stub_output_face = 0;
}

static void test_decode_failure_drops() {
    g_decode_ok = false;
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_E_DROPPED);
    CHECK(f.pixels == nullptr);
    CHECK(nsx_face_blur_release(&f) == NSX_FB_E_ARG);
    g_decode_ok = true;
}

static void test_drop_policy_on_inference_failure() {
    g_face_fault_inject = 2u | 8u;
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_E_DROPPED);
    CHECK(f.pixels == nullptr);
    g_face_fault_inject = 0u;
}

static void test_both_slots_held() {
    nsx_fb_frame_t a, b, c;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &a) == NSX_FB_OK);
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &b) == NSX_FB_OK);
    CHECK(a.pixels != b.pixels);
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &c) == NSX_FB_E_DROPPED);
    nsx_face_blur_release(&a);
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &c) == NSX_FB_OK);
    nsx_face_blur_release(&b);
    nsx_face_blur_release(&c);
}

static void test_camera_failures() {
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_next(&f) == NSX_FB_E_CAMERA);
    g_cam_init = 7u;
    CHECK(nsx_face_blur_camera_start() == NSX_FB_E_CAMERA);
    CHECK(!nsx_face_blur_camera_ready());
    g_cam_init = 0u;
    CHECK(nsx_face_blur_camera_start() == NSX_FB_OK);
    CHECK(nsx_face_blur_next(&f) == NSX_FB_OK);
    nsx_face_blur_release(&f);
    g_cam_capture = 9u;
    g_recover_calls = 0u;
    CHECK(nsx_face_blur_next(&f) == NSX_FB_E_CAMERA);
    CHECK(nsx_face_blur_next(&f) == NSX_FB_E_CAMERA);
    CHECK(g_recover_calls == 0u);
    CHECK(nsx_face_blur_camera_ready());
    g_cam_recover = 5u;
    CHECK(nsx_face_blur_next(&f) == NSX_FB_E_CAMERA);
    CHECK(g_recover_calls == 1u);
    CHECK(!nsx_face_blur_camera_ready());
    g_cam_capture = 0u;
    g_cam_recover = 0u;
    CHECK(nsx_face_blur_next(&f) == NSX_FB_E_CAMERA);
}

static void test_downsample() {
    std::vector<uint16_t> src(4 * 2, 0xFFFFu), dst(2 * 1, 0u);
    CHECK(nsx_face_blur_downsample_half(src.data(), 4u, 2u, dst.data(), 2u) == NSX_FB_OK);
    CHECK(dst[0] == 0xFFFFu && dst[1] == 0xFFFFu);
    CHECK(nsx_face_blur_downsample_half(src.data(), 4u, 2u, dst.data(), 1u) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_downsample_half(nullptr, 4u, 2u, dst.data(), 2u) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_downsample_half(src.data(), 4u, 2u, nullptr, 2u) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_downsample_half(src.data(), 3u, 2u, dst.data(), 2u) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_downsample_half(src.data(), 4u, 3u, dst.data(), 2u) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_downsample_half(src.data(), 0u, 0u, dst.data(), 2u) == NSX_FB_E_ARG);
    CHECK(nsx_face_blur_downsample_half(src.data(), 4u, 2u, src.data(), 8u) == NSX_FB_E_ARG);
    /* 2x2 of {0, 31, 0, 31} in the red channel rounds up to 16. */
    uint16_t mixed[4] = {0u, static_cast<uint16_t>(31u << 11), 0u, static_cast<uint16_t>(31u << 11)};
    uint16_t out = 0u;
    CHECK(nsx_face_blur_downsample_half(mixed, 2u, 2u, &out, 1u) == NSX_FB_OK);
    CHECK(out == (16u << 11));
}

/* The pixel model's runner: the stem gathers from the frame and there is no input tensor. A failed invoke (a
 * gather or operator error) blurs the whole frame and is not retried; fusion stays on for the next frame. */
static void test_stem_failure_without_input_tensor() {
    g_stub_no_input_tensor = true;
    g_stub_patch_used = true;
    g_stub_invoke_status = ModelStatus::kInvoke;
    nsx_fb_stats_t before, after;
    nsx_face_blur_stats(&before);
    int binds = g_binds, invokes = g_stub_invokes;
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK((f.flags & NSX_FB_FLAG_FALLBACK) != 0u && !frame_is_raw(f));
    CHECK(g_binds == binds + 1 && g_stub_invokes == invokes + 1);
    nsx_face_blur_stats(&after);
    CHECK(after.inference_errors == before.inference_errors + 1u);
    nsx_face_blur_release(&f);
    g_stub_invoke_status = ModelStatus::kOk;
    binds = g_binds;
    invokes = g_stub_invokes;
    g_stub_output_face = 1;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(g_binds == binds + 1 && g_stub_invokes == invokes + 1);
    CHECK(f.regions == 1u && (f.flags & NSX_FB_FLAG_FALLBACK) == 0u);
    nsx_face_blur_release(&f);
    g_stub_output_face = 0;
    g_stub_no_input_tensor = false;
}

/* Without fusion there is nothing to fill: the frame is blurred whole, the model never runs on stale input. */
static void test_unfused_without_input_tensor_fails_closed() {
    g_stub_no_input_tensor = true;
    const int invokes = g_stub_invokes;
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK((f.flags & NSX_FB_FLAG_FALLBACK) != 0u && !frame_is_raw(f));
    CHECK(g_stub_invokes == invokes);
    nsx_face_blur_release(&f);
    g_stub_no_input_tensor = false;
}

/* Runs last in the binary-model main: fusion was enabled at init (g_stub_feeds_first_conv). */
static void test_input_fusion() {
    nsx_fb_frame_t f;
    int binds = g_binds, invokes = g_stub_invokes;
    g_stub_patch_used = true;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(g_binds == binds + 1 && g_stub_invokes == invokes + 1);
    nsx_face_blur_release(&f);
    /* The fused layer did not take the frame: the input is filled and the model runs again. */
    binds = g_binds;
    invokes = g_stub_invokes;
    g_stub_patch_used = false;
    g_stub_output_face = 1;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(g_binds == binds + 1 && g_stub_invokes == invokes + 2);
    CHECK(f.regions == 1u && (f.flags & NSX_FB_FLAG_FALLBACK) == 0u);
    nsx_face_blur_release(&f);
    /* ... and fusion stays off for this model. */
    binds = g_binds;
    invokes = g_stub_invokes;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(g_binds == binds && g_stub_invokes == invokes + 1);
    nsx_face_blur_release(&f);
    g_stub_output_face = 0;
}

#if defined(SOFT_MODEL_TESTS)
int main() {
    nsx_fb_config_t c;
    nsx_face_blur_default_config(&c);
    g_stub_size = 192u;
    g_stub_out = 40u; /* neither S nor S / 4: refused */
    CHECK(nsx_face_blur_init(&c) == NSX_FB_E_MODEL);
#ifndef SOFT_DIV
#define SOFT_DIV 4
#endif
    g_stub_out = 192u / SOFT_DIV;
    CHECK(nsx_face_blur_init(&c) == NSX_FB_OK);
    nsx_fb_frame_t f;

    g_stub_output_face = 0;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(f.regions == 0u);
    CHECK(frame_is_raw(f));
    nsx_face_blur_release(&f);

    g_stub_output_face = 1;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK(f.regions == 1u);
    uint32_t changed = 0u;
    for (uint32_t y = 100; y < 140; ++y) {
        for (uint32_t x = 140; x < 180; ++x) {
            changed += f.pixels[y * 320 + x] != (((x ^ y) & 4u) != 0u ? kRaw : 0x07E0u);
        }
    }
    CHECK(changed > 1200u);
    CHECK(f.pixels[0] == 0x07E0u && f.pixels[320 * 240 - 1] == (((319u ^ 239u) & 4u) != 0u ? kRaw : 0x07E0u));
    nsx_face_blur_release(&f);

    g_stub_invoke_status = ModelStatus::kInvoke;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_OK);
    CHECK((f.flags & NSX_FB_FLAG_FALLBACK) != 0u);
    CHECK(!frame_is_raw(f));
    nsx_face_blur_release(&f);
    std::puts(g_failures == 0 ? "face_blur_api_test (soft model): ok" : "soft model test failed");
    return g_failures == 0 ? 0 : 1;
}
#elif defined(EXPECT_MODEL_CRC_FAILURE)
int main() {
    nsx_fb_config_t c;
    nsx_face_blur_default_config(&c);
    CHECK(nsx_face_blur_init(&c) == NSX_FB_E_MODEL);
    nsx_fb_frame_t f;
    CHECK(nsx_face_blur_process(kJpeg, sizeof(kJpeg), &f) == NSX_FB_E_STATE);
    CHECK(f.pixels == nullptr);
    std::puts(g_failures == 0 ? "face_blur_api_test (corrupt model): ok" : "corrupt model test failed");
    return g_failures == 0 ? 0 : 1;
}
#else
int main() {
    test_before_init();
    test_bad_config();
    test_model_load_failure_stays_closed();
    test_unreadable_weights_stay_closed();
    g_stub_feeds_first_conv = true;
    init_ok();
    test_arguments();
    test_no_face_passes_scene_through();
    test_face_is_blurred();
    test_inference_failure_blurs_whole_frame();
    test_blur_failure_never_emits_raw();
    test_decode_failure_drops();
    test_drop_policy_on_inference_failure();
    test_both_slots_held();
    test_camera_failures();
    test_downsample();
    test_stem_failure_without_input_tensor();
    test_input_fusion();
    test_unfused_without_input_tensor_fails_closed();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::puts("face_blur_api_test: ok");
    return 0;
}
#endif
