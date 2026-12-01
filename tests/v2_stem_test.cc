/* The pixel model's stem as the firmware runs it, on the host: nn_patchconv_s8 (scalar build) fed by a gather,
 * writing the input tensor of the generated body (its real context, tensors and constants; operators replaced by
 * tests/stubs/fbv2/fbv2_model_standin.c, as they need MVE). The stem output is checked bit-exact against LiteRT's
 * reference kernels on the full model (tests/fixtures/v2_stem_expected.bin, from tests/gen_v2_stem_fixture.py);
 * tests/check_v2_split.py checks that the body model turns that into the full model's output. */
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "fast_conv.h"
#include "model_runner.h"
#include "nn_kernels.h"

#define FBV2_STEM_STORAGE static const
#include "face_blur_v2_stem.h"

extern "C" {
extern int8_t g_standin_body_input[];
extern int32_t g_standin_fail_op;
extern int32_t g_standin_runs;
}

static int g_failures = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

constexpr int kH = FBV2_STEM_IN_H, kW = FBV2_STEM_IN_W, kC = FBV2_STEM_IN_C;
constexpr size_t kInBytes = static_cast<size_t>(kH) * kW * kC;
constexpr size_t kStemBytes = static_cast<size_t>(FBV2_STEM_OUT_H) * FBV2_STEM_OUT_W * FBV2_STEM_OUT_C;
constexpr size_t kOutBytes = 128u * 128u;
constexpr int kPatches = FBV2_STEM_OUT_H * FBV2_STEM_OUT_W;
constexpr int kAotOps = 27;

static int8_t g_image[kInBytes];
static int8_t g_expected[2][kStemBytes + kOutBytes];

/* Same values as pattern() in gen_v2_stem_fixture.py. */
static void make_input(int kind) {
    if (kind == 0) {
        uint32_t state = 12345u;
        for (size_t i = 0; i < kInBytes; ++i) {
            state = state * 1664525u + 1013904223u;
            g_image[i] = static_cast<int8_t>(static_cast<uint8_t>(state >> 24));
        }
        return;
    }
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            for (int c = 0; c < kC; ++c) {
                const bool disc = (y - 120) * (y - 120) + (x - 136) * (x - 136) < 70 * 70;
                const int v = (disc ? 200 - 20 * c : (x + y) / 2 + 30 * c) % 256;
                g_image[(static_cast<size_t>(y) * kW + x) * kC + c] = static_cast<int8_t>(v - 128);
            }
        }
    }
}

struct GatherCtx {
    int calls;
    int fail_at; /* 1-based call that fails; 0 = never */
};

static int gather(void *ctx, int32_t oy, int32_t ox, int32_t kh, int32_t kw, int8_t *dst) {
    GatherCtx *g = static_cast<GatherCtx *>(ctx);
    if (++g->calls == g->fail_at || oy < 0 || ox < 0 || (oy + 1) * kh > kH || (ox + 1) * kw > kW) {
        return -1;
    }
    for (int32_t r = 0; r < kh; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * kw * kC,
                    g_image + ((static_cast<size_t>(oy) * kh + r) * kW + static_cast<size_t>(ox) * kw) * kC,
                    static_cast<size_t>(kw) * kC);
    }
    return 0;
}

class CountingHook final : public OpHook {
public:
    void op_begin() override {
        CHECK(!open_);
        open_ = true;
        ++begins;
    }
    void op_end() override {
        CHECK(open_);
        open_ = false;
        ++ends;
    }
    int begins = 0, ends = 0;

private:
    bool open_ = false;
};

static const nn_patchconv_params_t kStem = {FBV2_STEM_IN_H, FBV2_STEM_IN_W, FBV2_STEM_IN_C, FBV2_STEM_KH,
                                            FBV2_STEM_KW, FBV2_STEM_OUT_H, FBV2_STEM_OUT_W, FBV2_STEM_OUT_C,
                                            FBV2_STEM_OUTPUT_ZERO_POINT, FBV2_STEM_ACT_MIN, FBV2_STEM_ACT_MAX};
alignas(16) static int8_t g_patch[2 * FBV2_STEM_KH * FBV2_STEM_KW * FBV2_STEM_IN_C + 16];
static int8_t g_stem_out[kStemBytes];

static int run_stem(const int8_t *input, nn_patch_gather_fn fn, void *ctx, int8_t *patch = g_patch) {
    return nn_patchconv_s8(&kStem, input, fbv2_stem_filter, fbv2_stem_bias, fbv2_stem_mult, fbv2_stem_shift, patch,
                           g_stem_out, fn, ctx);
}

static void test_stem_matches_litert(int kind) {
    make_input(kind);
    std::memset(g_stem_out, 0x55, sizeof(g_stem_out));
    GatherCtx g = {0, 0};
    CHECK(run_stem(nullptr, gather, &g) == 0);
    CHECK(g.calls == kPatches);
    CHECK(std::memcmp(g_stem_out, g_expected[kind], kStemBytes) == 0);
    std::memset(g_stem_out, 0x55, sizeof(g_stem_out));
    CHECK(run_stem(g_image, nullptr, nullptr) == 0);
    CHECK(std::memcmp(g_stem_out, g_expected[kind], kStemBytes) == 0);
}

static void test_runner_feeds_body(ModelRunner &runner, CountingHook &hook, int kind) {
    make_input(kind);
    std::memset(g_standin_body_input, 0x55, kStemBytes);
    GatherCtx g = {0, 0};
    CHECK(fast_conv_bind_input(runner.input().data, gather, &g));
    hook.begins = hook.ends = 0;
    const int32_t runs = g_standin_runs;
    CHECK(runner.invoke() == ModelStatus::kOk);
    CHECK(fast_conv_unbind_input());
    CHECK(g.calls == kPatches && g_standin_runs == runs + 1);
    CHECK(hook.begins == 1 + kAotOps && hook.ends == hook.begins);
    CHECK(std::memcmp(g_standin_body_input, g_expected[kind], kStemBytes) == 0);
    ModelOutput out;
    CHECK(runner.output(0u, &out) && out.bytes == kOutBytes && out.data != nullptr);
    CHECK(out.rank == 4u && out.dims[1] == 128u && out.dims[2] == 128u && out.dims[3] == 1u);
}

/* A gather failure anywhere in the frame fails the invoke; the binding still counts as used, so the caller does
 * not refill an input tensor that does not exist; the next frame runs normally. */
static void test_gather_failure_fails_closed(ModelRunner &runner, CountingHook &hook) {
    for (int fail_at : {1, kPatches / 2, kPatches}) {
        GatherCtx g = {0, fail_at};
        CHECK(fast_conv_bind_input(nullptr, gather, &g));
        hook.begins = hook.ends = 0;
        CHECK(runner.invoke() == ModelStatus::kInvoke);
        CHECK(std::strstr(runner.last_error(), "stem") != nullptr);
        CHECK(fast_conv_unbind_input());
        CHECK(g.calls == fail_at);
        CHECK(hook.begins == 1 && hook.ends == 1); /* the compiled body never ran */
    }
    test_runner_feeds_body(runner, hook, 1);
}

/* An operator error in the compiled body fails the invoke with its status; the next frame runs normally. */
static void test_body_failure_fails(ModelRunner &runner, CountingHook &hook) {
    g_standin_fail_op = 5;
    GatherCtx g = {0, 0};
    CHECK(fast_conv_bind_input(nullptr, gather, &g));
    hook.begins = hook.ends = 0;
    CHECK(runner.invoke() == ModelStatus::kInvoke);
    CHECK(fast_conv_unbind_input());
    CHECK(std::strstr(runner.last_error(), "model_run status 14") != nullptr);
    CHECK(hook.begins == 1 + 6 && hook.ends == hook.begins);
    g_standin_fail_op = -1;
    test_runner_feeds_body(runner, hook, 0);
}

static void test_unbound_invoke_fails(ModelRunner &runner) {
    CHECK(!fast_conv_bind_input(nullptr, nullptr, nullptr));
    CHECK(runner.invoke() == ModelStatus::kInvoke);
    CHECK(std::strstr(runner.last_error(), "not bound") != nullptr);
    CHECK(!fast_conv_unbind_input());
    /* An unbind consumes the binding. */
    GatherCtx g = {0, 0};
    CHECK(fast_conv_bind_input(nullptr, gather, &g));
    CHECK(!fast_conv_unbind_input());
    CHECK(runner.invoke() == ModelStatus::kInvoke);
    CHECK(g.calls == 0);
}

static void test_kernel_rejects_bad_arguments() {
    CHECK(nn_patchconv_s8_check(&kStem) == 0);
    CHECK(nn_patchconv_s8_check(nullptr) != 0);
    struct Case {
        const char *what;
        void (*edit)(nn_patchconv_params_t &);
    };
    const Case cases[] = {
        {"out_c not a multiple of 4", [](nn_patchconv_params_t &p) { p.out_c = 30; }},
        {"out_c zero", [](nn_patchconv_params_t &p) { p.out_c = 0; }},
        {"k not a multiple of 16", [](nn_patchconv_params_t &p) { p.kh = p.kw = 3; }},
        {"k above the limit", [](nn_patchconv_params_t &p) { p.kh = p.kw = 16; }},
        {"kernel dims that overflow k", [](nn_patchconv_params_t &p) { p.kh = 1 << 20; p.kw = 1 << 12; }},
        {"output taller than the input tiles", [](nn_patchconv_params_t &p) { p.out_h = 33; }},
        {"output wider than the input tiles", [](nn_patchconv_params_t &p) { p.out_w = 33; }},
        {"negative input height", [](nn_patchconv_params_t &p) { p.in_h = -256; }},
        {"act_min above act_max", [](nn_patchconv_params_t &p) { p.act_min = 10; p.act_max = 9; }},
        {"act_max out of int8", [](nn_patchconv_params_t &p) { p.act_max = 128; }},
        {"act_min out of int8", [](nn_patchconv_params_t &p) { p.act_min = -129; }},
        {"zero point out of int8", [](nn_patchconv_params_t &p) { p.output_zero_point = -129; }},
    };
    for (const Case &c : cases) {
        nn_patchconv_params_t p = kStem;
        c.edit(p);
        if (nn_patchconv_s8_check(&p) == 0) {
            std::fprintf(stderr, "accepted: %s\n", c.what);
            ++g_failures;
        }
        std::memset(g_stem_out, 0x55, sizeof(g_stem_out));
        GatherCtx g = {0, 0};
        CHECK(nn_patchconv_s8(&p, nullptr, fbv2_stem_filter, fbv2_stem_bias, fbv2_stem_mult, fbv2_stem_shift, g_patch,
                              g_stem_out, gather, &g) != 0);
        CHECK(g.calls == 0 && g_stem_out[0] == 0x55);
    }
    make_input(0);
    GatherCtx g = {0, 0};
    CHECK(run_stem(nullptr, nullptr, nullptr) != 0); /* neither input nor gather */
    CHECK(run_stem(g_image, nullptr, nullptr, g_patch + 1) != 0); /* misaligned patch buffer */
    CHECK(run_stem(g_image, nullptr, nullptr, nullptr) != 0);
    CHECK(nn_patchconv_s8(&kStem, g_image, nullptr, fbv2_stem_bias, fbv2_stem_mult, fbv2_stem_shift, g_patch,
                          g_stem_out, nullptr, nullptr) != 0);
    CHECK(nn_patchconv_s8(&kStem, g_image, fbv2_stem_filter, nullptr, fbv2_stem_mult, fbv2_stem_shift, g_patch,
                          g_stem_out, nullptr, nullptr) != 0);
    CHECK(nn_patchconv_s8(&kStem, g_image, fbv2_stem_filter, fbv2_stem_bias, nullptr, fbv2_stem_shift, g_patch,
                          g_stem_out, nullptr, nullptr) != 0);
    CHECK(nn_patchconv_s8(&kStem, g_image, fbv2_stem_filter, fbv2_stem_bias, fbv2_stem_mult, nullptr, g_patch,
                          g_stem_out, nullptr, nullptr) != 0);
    CHECK(nn_patchconv_s8(&kStem, g_image, fbv2_stem_filter, fbv2_stem_bias, fbv2_stem_mult, fbv2_stem_shift, g_patch,
                          nullptr, gather, &g) != 0);
    CHECK(g.calls == 0);
    /* A shift outside CMSIS-NN's range is refused rather than overflowing. */
    int32_t shift[FBV2_STEM_OUT_C];
    std::memcpy(shift, fbv2_stem_shift, sizeof(shift));
    shift[FBV2_STEM_OUT_C - 1] = 31;
    CHECK(nn_patchconv_s8(&kStem, g_image, fbv2_stem_filter, fbv2_stem_bias, fbv2_stem_mult, shift, g_patch,
                          g_stem_out, nullptr, nullptr) != 0);
}

static bool read_fixture(const char *path) {
    std::FILE *f = std::fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    const size_t n = std::fread(g_expected, 1, sizeof(g_expected), f);
    const bool at_end = std::fgetc(f) == EOF;
    std::fclose(f);
    return n == sizeof(g_expected) && at_end;
}

int main(int argc, char **argv) {
    if (argc != 2 || !read_fixture(argv[1])) {
        std::fprintf(stderr, "usage: %s tests/fixtures/v2_stem_expected.bin (%zu bytes)\n", argv[0],
                     sizeof(g_expected));
        return 2;
    }
    test_kernel_rejects_bad_arguments();
    test_stem_matches_litert(0);
    test_stem_matches_litert(1);

    CountingHook hook;
    ModelRunner runner(&hook);
    CHECK(runner.invoke() == ModelStatus::kNotLoaded);
    uint32_t bytes = 0u, crc = 0u;
    CHECK(!runner.weights_crc(&bytes, &crc));
    CHECK(!runner.input_feeds_only_first_conv());
    CHECK(runner.load() == ModelStatus::kOk);
    CHECK(runner.input_feeds_only_first_conv());
    const ModelInput &in = runner.input();
    CHECK(in.width == kW && in.height == kH && in.channels == kC && in.data == nullptr && in.bytes == 0u);
    CHECK(in.scale == FBV2_STEM_INPUT_SCALE && in.zero_point == FBV2_STEM_INPUT_ZERO_POINT);
    CHECK(runner.weights_crc(&bytes, &crc));
    CHECK(bytes == NSX_FB_MODEL_SIZE && crc == NSX_FB_MODEL_CRC32);

    test_unbound_invoke_fails(runner);
    test_runner_feeds_body(runner, hook, 0);
    test_runner_feeds_body(runner, hook, 1);
    test_gather_failure_fails_closed(runner, hook);
    test_body_failure_fails(runner, hook);

#if NSX_FB_SELFTEST
    /* The stand-in body cannot match LiteRT, so the self-test must fail closed, then leave the runner usable. */
    hook.begins = hook.ends = 0;
    CHECK(!runner.self_test());
    CHECK(std::strstr(runner.last_error(), "LiteRT") != nullptr);
    CHECK(hook.begins == 0); /* no operator hook during the self-test */
    CHECK(!fast_conv_unbind_input());
    test_runner_feeds_body(runner, hook, 0);
#endif
    runner.unload();
#if NSX_FB_SELFTEST
    CHECK(!runner.self_test());
#endif
    CHECK(runner.invoke() == ModelStatus::kNotLoaded);
    CHECK(!runner.input_feeds_only_first_conv());
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::puts("v2_stem_test: ok");
    return 0;
}
