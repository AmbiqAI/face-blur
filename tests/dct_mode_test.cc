/*
 * dct_mode with real camera JPEGs and a stub model: pass-through, face blur, the model input layout,
 * every forced failure (fail-closed fallback or drop), configuration and output-slot handling.
 */
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "am_mcu_apollo.h"
#include "dct_mode.h"
#include "face_blur_types.h"
#include "jpeg_dct.h"
#include "model_runner.h"

dwt_stub_t g_dwt_stub = {1u, 0u};
coredebug_stub_t g_coredebug_stub = {1u};
extern "C" volatile uint32_t g_dct_fault_inject;

static int g_failures;
static int g_checks;
#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

/* Stub runner: [1,32,40,66] input, [1,32,40,1] output filled from g_logits. */
ModelStatus g_stub_load_status = ModelStatus::kOk;
ModelStatus g_stub_invoke_status = ModelStatus::kOk;
int8_t g_stub_output_value = -128;
int g_stub_output_face = 0;
uint16_t g_stub_size = 0u;
bool g_stub_feeds_first_conv = false;
int g_stub_invokes = 0;

static int8_t g_input[32 * 40 * 66];
static int8_t g_logits[32 * 40];
static uint16_t g_out_dims[4] = {1u, 32u, 40u, 1u};
static uint16_t g_in_channels = 66u;
static std::vector<int8_t> g_seen_input;

ModelStatus ModelRunner::load(const uint8_t *, size_t) {
    if (g_stub_load_status != ModelStatus::kOk) {
        return g_stub_load_status;
    }
    input_ = {40u, 32u, static_cast<uint8_t>(g_in_channels), NSXV_DTYPE_INT8, 1.0f, 0, g_input,
              static_cast<uint32_t>(32u * 40u * g_in_channels)};
    loaded_ = true;
    return ModelStatus::kOk;
}

ModelStatus ModelRunner::invoke() {
    ++g_stub_invokes;
    g_seen_input.assign(g_input, g_input + sizeof(g_input));
    return g_stub_invoke_status;
}

bool ModelRunner::output(uint32_t index, ModelOutput *out) const {
    if (index != 0u || !loaded_) {
        return false;
    }
    *out = {NSXV_DTYPE_INT8, 4u, {g_out_dims[0], g_out_dims[1], g_out_dims[2], g_out_dims[3]}, 0.1f, 0,
            sizeof(g_logits), g_logits};
    return true;
}

static ModelRunner *g_runner_ptr;

static std::vector<uint8_t> g_stages;
static uint8_t g_stage_at_invoke = 0xFFu;

static void record_stage(uint8_t stage) {
    g_stages.push_back(stage);
}

static bool invoke_stub(uint32_t *us) {
    g_stage_at_invoke = g_stages.empty() ? 0xFFu : g_stages.back();
    *us = 1u;
    return g_runner_ptr->invoke() == ModelStatus::kOk;
}

static std::vector<uint8_t> load(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(2);
    }
    std::vector<uint8_t> v;
    int c;
    while ((c = std::fgetc(f)) != EOF) {
        v.push_back(static_cast<uint8_t>(c));
    }
    std::fclose(f);
    return v;
}

static int16_t g_y[1200 * 64], g_cb[600 * 64], g_cr[600 * 64];
static const jpeg_dct_planes_t g_planes = {g_y, g_cb, g_cr, 1200u, 600u, nullptr, 0u, nullptr, 0u};
static jpeg_dct_decoder_t g_dec;

static bool decode(const uint8_t *jpeg, uint32_t len) {
    jpeg_dct_info_t info;
    return jpeg_dct_parse(jpeg, len, &info) == JPEG_DCT_OK && jpeg_dct_decode(&info, &g_dec, &g_planes) == JPEG_DCT_OK;
}

static bool block_has_ac(uint32_t i) {
    for (uint32_t k = 1u; k < 64u; ++k) {
        if (g_y[64u * i + k] != 0) {
            return true;
        }
    }
    return false;
}

static void face_square(uint32_t y0, uint32_t y1, uint32_t x0, uint32_t x1) {
    std::memset(g_logits, -128, sizeof(g_logits));
    for (uint32_t y = y0; y < y1; ++y) {
        std::memset(g_logits + y * 40u + x0, 127, x1 - x0);
    }
}

/* Processes one frame and returns the claimed output (released at once unless keep). */
static std::vector<uint8_t> run(ModelRunner &runner, const std::vector<uint8_t> &jpeg, DctModeResult *r, bool *ok,
                                bool keep = false, int *slot_out = nullptr) {
    *ok = dct_mode_process(jpeg.data(), static_cast<uint32_t>(jpeg.size()), runner, invoke_stub, r);
    std::vector<uint8_t> out;
    if (*ok) {
        int slot = -1;
        uint32_t bytes = 0u;
        const uint8_t *p = dct_mode_claim_send(&slot, &bytes);
        CHECK(p != nullptr && bytes > 0u);
        if (p != nullptr) {
            out.assign(p, p + bytes);
        }
        if (keep && slot_out != nullptr) {
            *slot_out = slot;
        } else {
            dct_mode_release(slot);
        }
    }
    return out;
}

static void test_model_contract(ModelRunner &runner) {
    char why[96];
    CHECK(dct_mode_model_ok(runner, why, sizeof(why)));
    g_out_dims[1] = 30u;
    CHECK(!dct_mode_model_ok(runner, why, sizeof(why)));
    g_out_dims[1] = 32u;
    g_in_channels = 3u;
    runner.load(nullptr, 0u);
    CHECK(!dct_mode_model_ok(runner, why, sizeof(why)));
    g_in_channels = 66u;
    runner.load(nullptr, 0u);
    CHECK(dct_mode_model_ok(runner, why, sizeof(why)));
    runner.unload();
    CHECK(!dct_mode_model_ok(runner, why, sizeof(why)));
    runner.load(nullptr, 0u);
    CHECK(dct_mode_model_ok(runner, why, sizeof(why)));

    CHECK(!dct_mode_configure(0.0f, 40u, false, why, sizeof(why)));
    CHECK(!dct_mode_configure(1.0f, 40u, false, why, sizeof(why)));
    CHECK(!dct_mode_configure(0.35f, 0u, false, why, sizeof(why)));
    CHECK(dct_mode_configure(0.35f, 40u, false, why, sizeof(why)));
    CHECK(dct_mode_configure(kDctDefaultThreshold, 40u, false, why, sizeof(why)));
}

static void test_pass_through_and_input(ModelRunner &runner, const std::vector<uint8_t> &jpeg) {
    std::memset(g_logits, -128, sizeof(g_logits));
    DctModeResult r;
    bool ok = false;
    const std::vector<uint8_t> out = run(runner, jpeg, &r, &ok);
    CHECK(ok && (r.flags & NSXV_FACE_FLAG_SANITIZED) != 0u && (r.flags & NSXV_FACE_FLAG_FALLBACK) == 0u);
    CHECK(r.regions == 0u);
    CHECK(out == jpeg); /* nothing to blur: the camera's own bytes */

    /* The model saw the coefficients clamped to int8, then two zero rows. */
    CHECK(decode(jpeg.data(), static_cast<uint32_t>(jpeg.size())));
    bool same = g_seen_input.size() == sizeof(g_input);
    for (uint32_t b = 0u; same && b < 1200u; ++b) {
        for (uint32_t k = 0u; k < 64u; ++k) {
            int v = g_y[64u * b + k];
            v = v < -128 ? -128 : (v > 127 ? 127 : v);
            same &= g_seen_input[66u * b + k] == v;
        }
        int cb = g_cb[64u * ((b / 40u) * 20u + (b % 40u) / 2u)];
        cb = cb < -128 ? -128 : (cb > 127 ? 127 : cb);
        same &= g_seen_input[66u * b + 64u] == cb;
    }
    for (uint32_t i = 1200u * 66u; same && i < sizeof(g_input); ++i) {
        same &= g_seen_input[i] == 0;
    }
    CHECK(same);
}

static void test_face_blur(ModelRunner &runner, const std::vector<uint8_t> &jpeg) {
    face_square(10u, 18u, 16u, 24u);
    DctModeResult r;
    bool ok = false;
    const std::vector<uint8_t> out = run(runner, jpeg, &r, &ok);
    CHECK(ok && r.regions == 1u && (r.flags & NSXV_FACE_FLAG_FALLBACK) == 0u);
    CHECK(out != jpeg);
    CHECK(decode(out.data(), static_cast<uint32_t>(out.size())));
    bool face_flat = true;
    for (uint32_t y = 10u; y < 18u; ++y) {
        for (uint32_t x = 16u; x < 24u; ++x) {
            face_flat &= !block_has_ac(y * 40u + x);
        }
    }
    CHECK(face_flat);
    static int16_t y_out[1200 * 64];
    std::memcpy(y_out, g_y, sizeof(y_out));
    CHECK(decode(jpeg.data(), static_cast<uint32_t>(jpeg.size())));
    CHECK(std::memcmp(y_out, g_y, 64u * 9u * 40u * sizeof(int16_t)) == 0); /* rows 0-8 untouched */

    /* Two separate faces are two regions. */
    face_square(2u, 6u, 2u, 6u);
    for (uint32_t y = 20u; y < 26u; ++y) {
        std::memset(g_logits + y * 40u + 30u, 127, 6u);
    }
    run(runner, jpeg, &r, &ok);
    CHECK(ok && r.regions == 2u);
}

static bool all_flat(const std::vector<uint8_t> &out) {
    if (!decode(out.data(), static_cast<uint32_t>(out.size()))) {
        return false;
    }
    for (uint32_t i = 0u; i < 1200u; ++i) {
        if (block_has_ac(i)) {
            return false;
        }
    }
    return true;
}

static void test_failures(ModelRunner &runner, const std::vector<uint8_t> &jpeg) {
    char why[96];
    std::memset(g_logits, -128, sizeof(g_logits));
    DctModeResult r;
    bool ok = false;

    g_dct_fault_inject = 1u; /* decode */
    run(runner, jpeg, &r, &ok);
    CHECK(!ok && (r.flags & NSXV_FACE_FLAG_DECODE_FAILED) && (r.flags & NSXV_FACE_FLAG_DROPPED));

    const uint32_t kFaults[3] = {2u, 4u, 32u}; /* inference, blur, encode -> whole-frame smear */
    for (uint32_t f : kFaults) {
        g_dct_fault_inject = f;
        const std::vector<uint8_t> out = run(runner, jpeg, &r, &ok);
        CHECK(ok && (r.flags & NSXV_FACE_FLAG_FALLBACK) != 0u && (r.flags & NSXV_FACE_FLAG_SANITIZED) != 0u);
        CHECK(all_flat(out));
        g_dct_fault_inject = f | 8u; /* drop policy */
        run(runner, jpeg, &r, &ok);
        CHECK(!ok && (r.flags & NSXV_FACE_FLAG_DROPPED) != 0u);
    }
    g_dct_fault_inject = 0u;

    g_stub_invoke_status = ModelStatus::kInvoke;
    std::vector<uint8_t> out = run(runner, jpeg, &r, &ok);
    CHECK(ok && (r.flags & NSXV_FACE_FLAG_INFERENCE_FAILED) && (r.flags & NSXV_FACE_FLAG_FALLBACK) && all_flat(out));
    CHECK(dct_mode_configure(0.35f, 40u, true, why, sizeof(why)));
    run(runner, jpeg, &r, &ok);
    CHECK(!ok);
    CHECK(dct_mode_configure(0.35f, 40u, false, why, sizeof(why)));
    g_stub_invoke_status = ModelStatus::kOk;

    /* Malformed model output: fallback, not a raw frame. */
    g_out_dims[2] = 39u;
    out = run(runner, jpeg, &r, &ok);
    CHECK(ok && (r.flags & NSXV_FACE_FLAG_FALLBACK) && all_flat(out));
    g_out_dims[2] = 40u;

    /* Corrupt or foreign JPEGs are dropped. */
    std::vector<uint8_t> cut(jpeg.begin(), jpeg.begin() + static_cast<long>(jpeg.size() / 2));
    cut.push_back(0xFF);
    cut.push_back(0xD9);
    run(runner, cut, &r, &ok);
    CHECK(!ok && (r.flags & NSXV_FACE_FLAG_DECODE_FAILED));
    std::vector<uint8_t> narrow = jpeg;
    for (size_t i = 2; i + 9 < narrow.size(); ++i) {
        if (narrow[i] == 0xFF && narrow[i + 1] == 0xC0) {
            narrow[i + 7] = 0x00; /* width 320 -> 160 */
            narrow[i + 8] = 0xA0;
            break;
        }
    }
    run(runner, narrow, &r, &ok);
    CHECK(!ok && (r.flags & NSXV_FACE_FLAG_DECODE_FAILED));
    CHECK(!dct_mode_process(nullptr, 10u, runner, invoke_stub, &r));
    CHECK(!dct_mode_process(jpeg.data(), 0u, runner, invoke_stub, &r));
    CHECK(!dct_mode_process(jpeg.data(), static_cast<uint32_t>(jpeg.size()), runner, nullptr, &r));
    CHECK(!dct_mode_process(jpeg.data(), static_cast<uint32_t>(jpeg.size()), runner, invoke_stub, nullptr));
}

static void test_slots(ModelRunner &runner, const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    std::memset(g_logits, -128, sizeof(g_logits));
    dct_mode_invalidate();
    DctModeResult r;
    int sending = -1;
    bool ok = false;
    const std::vector<uint8_t> first = run(runner, a, &r, &ok, true, &sending);
    CHECK(ok && first == a);
    /* While `a` is being sent, two more frames: the second replaces the first, unsent one. */
    const uint32_t dropped = dct_mode_dropped();
    CHECK(dct_mode_process(b.data(), static_cast<uint32_t>(b.size()), runner, invoke_stub, &r));
    CHECK(dct_mode_process(a.data(), static_cast<uint32_t>(a.size()), runner, invoke_stub, &r));
    CHECK(dct_mode_dropped() == dropped + 1u);
    int slot = -1;
    uint32_t bytes = 0u;
    const uint8_t *p = dct_mode_claim_send(&slot, &bytes);
    CHECK(p != nullptr && slot != sending && bytes == a.size() && std::memcmp(p, a.data(), bytes) == 0);
    /* Both buffers in flight: nothing to claim, and processing has nowhere to write. */
    CHECK(dct_mode_claim_send(nullptr, nullptr) == nullptr);
    CHECK(!dct_mode_process(a.data(), static_cast<uint32_t>(a.size()), runner, invoke_stub, &r));
    CHECK((r.flags & NSXV_FACE_FLAG_DROPPED) != 0u);
    dct_mode_release(slot);
    dct_mode_release(sending);
    dct_mode_release(-1);
    dct_mode_release(2);
    CHECK(dct_mode_process(a.data(), static_cast<uint32_t>(a.size()), runner, invoke_stub, &r));
    dct_mode_invalidate();
    CHECK(dct_mode_claim_send(nullptr, nullptr) == nullptr);
}

static bool stages_are(std::initializer_list<uint8_t> want) {
    return g_stages == std::vector<uint8_t>(want);
}

static void test_stage_hook(ModelRunner &runner, const std::vector<uint8_t> &jpeg) {
    std::memset(g_logits, -128, sizeof(g_logits));
    dct_mode_invalidate();
    dct_mode_set_stage_hook(record_stage);
    DctModeResult r;
    bool ok = false;

    g_stages.clear();
    run(runner, jpeg, &r, &ok);
    CHECK(ok && stages_are({1u, 3u, 2u, 0u}) && g_stage_at_invoke == 3u);

    /* Every failure path still ends idle; a decode failure never reports inference. */
    g_stages.clear();
    g_dct_fault_inject = 1u;
    run(runner, jpeg, &r, &ok);
    CHECK(!ok && stages_are({1u, 0u}));
    const uint32_t kFaults[4] = {2u, 4u, 32u, 2u | 8u};
    for (uint32_t f : kFaults) {
        g_stages.clear();
        g_dct_fault_inject = f;
        run(runner, jpeg, &r, &ok);
        CHECK(stages_are({1u, 3u, 2u, 0u}));
    }
    g_dct_fault_inject = 0u;
    g_stages.clear();
    g_stub_invoke_status = ModelStatus::kInvoke;
    run(runner, jpeg, &r, &ok);
    g_stub_invoke_status = ModelStatus::kOk;
    CHECK(stages_are({1u, 3u, 2u, 0u}));

    /* Rejected calls report nothing, so the monitor never leaves idle for them. */
    g_stages.clear();
    CHECK(!dct_mode_process(nullptr, 10u, runner, invoke_stub, &r));
    CHECK(!dct_mode_process(jpeg.data(), 0u, runner, invoke_stub, &r));
    CHECK(!dct_mode_process(jpeg.data(), static_cast<uint32_t>(jpeg.size()), runner, nullptr, &r));
    CHECK(g_stages.empty());
    int a = -1;
    int b = -1;
    CHECK(dct_mode_process(jpeg.data(), static_cast<uint32_t>(jpeg.size()), runner, invoke_stub, &r));
    CHECK(dct_mode_claim_send(&a, nullptr) != nullptr);
    CHECK(dct_mode_process(jpeg.data(), static_cast<uint32_t>(jpeg.size()), runner, invoke_stub, &r));
    CHECK(dct_mode_claim_send(&b, nullptr) != nullptr);
    g_stages.clear();
    CHECK(!dct_mode_process(jpeg.data(), static_cast<uint32_t>(jpeg.size()), runner, invoke_stub, &r)); /* no slot */
    CHECK(g_stages.empty());
    dct_mode_release(a);
    dct_mode_release(b);

    /* A NULL hook is never called. */
    dct_mode_set_stage_hook(nullptr);
    g_stages.clear();
    run(runner, jpeg, &r, &ok);
    CHECK(ok && g_stages.empty());
    dct_mode_invalidate();
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <camera.jpg> <camera.jpg>\n", argv[0]);
        return 2;
    }
    const std::vector<uint8_t> a = load(argv[1]);
    const std::vector<uint8_t> b = load(argv[2]);
    ModelRunner runner(nullptr, 0u, nullptr, 0u, nullptr);
    g_runner_ptr = &runner;
    DctModeResult r;
    CHECK(!dct_mode_process(a.data(), static_cast<uint32_t>(a.size()), runner, invoke_stub, &r)); /* unconfigured */
    runner.load(nullptr, 0u);
    test_model_contract(runner);
    test_pass_through_and_input(runner, a);
    test_face_blur(runner, a);
    test_failures(runner, b);
    test_slots(runner, a, b);
    test_stage_hook(runner, a);
    std::printf("dct_mode_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
