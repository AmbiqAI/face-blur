#include <cstring>

#include "crc32.h"
#include "fast_conv.h"
#include "model_runner.h"

#if NSX_FB_DCT
#include "fbdct_model.h"
#define AOT(name) fbdct_##name
#define NSX_FB_V2_STEM 0
/* face_blur_dct: int8 [1,32,40,66] DCT coefficients in, int8 [1,32,40,1] block weights out. */
constexpr uint16_t kInH = 32u, kInW = 40u;
constexpr uint8_t kInC = 66u;
constexpr uint16_t kOutH = 32u, kOutW = 40u;
constexpr uint32_t kAotInBytes = static_cast<uint32_t>(kInH) * kInW * kInC;
#else
#include "fbv2_model.h"
#include "nn_kernels.h"
#define AOT(name) fbv2_##name
#define NSX_FB_V2_STEM 1
/* Static, not const: the table is initialized data, which the linker places in DTCM. */
#define FBV2_STEM_STORAGE static
#include "face_blur_v2_stem.h"
/* face_blur_soft256_v2: int8 [1,256,256,3] RGB in, int8 [1,128,128,1] soft blur weights out. The stem (operator 0)
 * runs here as a patch convolution fed straight from the camera frame; the compiled module is the rest. */
constexpr uint16_t kInH = FBV2_STEM_IN_H, kInW = FBV2_STEM_IN_W;
constexpr uint8_t kInC = FBV2_STEM_IN_C;
constexpr uint16_t kOutH = 128u, kOutW = 128u;
constexpr uint32_t kAotInBytes = static_cast<uint32_t>(FBV2_STEM_OUT_H) * FBV2_STEM_OUT_W * FBV2_STEM_OUT_C;
constexpr int32_t kStemK = FBV2_STEM_KH * FBV2_STEM_KW * FBV2_STEM_IN_C;
static_assert(sizeof(fbv2_stem_filter) == static_cast<size_t>(FBV2_STEM_OUT_C) * kStemK, "stem table size");
static_assert(FBV2_STEM_IN_H == FBV2_STEM_OUT_H * FBV2_STEM_KH && FBV2_STEM_IN_W == FBV2_STEM_OUT_W * FBV2_STEM_KW,
              "the stem tiles its input exactly");
#endif

#if NSX_FB_SELFTEST
#include "selftest_expected.h"
#if NSX_FB_V2_STEM
#define NSX_FB_SELFTEST_BYTES NSX_FB_SELFTEST_V2_OUTPUT_BYTES
#define NSX_FB_SELFTEST_CRC32 NSX_FB_SELFTEST_V2_CRC32
#else
#define NSX_FB_SELFTEST_BYTES NSX_FB_SELFTEST_DCT_OUTPUT_BYTES
#define NSX_FB_SELFTEST_CRC32 NSX_FB_SELFTEST_DCT_CRC32
#endif
/* SWD: 0 not run, 1 passed, 2 failed; the output CRC the model produced. */
extern "C" volatile uint32_t g_fb_selftest_result;
volatile uint32_t g_fb_selftest_result = 0u;
extern "C" volatile uint32_t g_fb_selftest_crc;
volatile uint32_t g_fb_selftest_crc = 0u;
#endif

static_assert(AOT(num_inputs) == 1 && AOT(num_outputs) == 1, "the face-blur models have one input and one output");
static_assert(AOT(input_0_nbytes) == kAotInBytes, "input shape does not match the module");
static_assert(AOT(output_0_nbytes) == static_cast<uint32_t>(kOutH) * kOutW, "output shape does not match the module");

namespace {

AOT(model_context_t) g_ctx;

#if NSX_FB_V2_STEM
constexpr nn_patchconv_params_t kStem = {FBV2_STEM_IN_H, FBV2_STEM_IN_W, FBV2_STEM_IN_C, FBV2_STEM_KH, FBV2_STEM_KW,
                                         FBV2_STEM_OUT_H, FBV2_STEM_OUT_W, FBV2_STEM_OUT_C,
                                         FBV2_STEM_OUTPUT_ZERO_POINT, FBV2_STEM_ACT_MIN, FBV2_STEM_ACT_MAX};
alignas(16) int8_t g_patch[2 * kStemK];

struct StemBinding {
    FastConvGather gather;
    void *ctx;
    bool used;
};
StemBinding g_bind = {nullptr, nullptr, false};

const void *const kStemTables[] = {fbv2_stem_filter, fbv2_stem_bias, fbv2_stem_mult, fbv2_stem_shift};
const size_t kStemTableBytes[] = {sizeof(fbv2_stem_filter), sizeof(fbv2_stem_bias), sizeof(fbv2_stem_mult),
                                  sizeof(fbv2_stem_shift)};
#endif

void op_callback(int32_t op, AOT(operator_state_t) state, int32_t status, void *user_data) {
    (void)op;
    (void)status;
    OpHook *hook = static_cast<OpHook *>(user_data);
    if (hook == nullptr) {
        return;
    }
    if (state == AOT(op_state_run_started)) {
        hook->op_begin();
    } else if (state == AOT(op_state_run_finished)) {
        hook->op_end();
    }
}

void set_error(char *dst, size_t len, const char *what, int32_t status) {
    char digits[12];
    uint32_t v = status < 0 ? static_cast<uint32_t>(-(status + 1)) + 1u : static_cast<uint32_t>(status);
    size_t n = 0u;
    do {
        digits[n++] = static_cast<char>('0' + v % 10u);
        v /= 10u;
    } while (v != 0u && n < sizeof(digits));
    size_t i = 0u;
    for (const char *p = what; *p != '\0' && i + 1u < len; ++p) {
        dst[i++] = *p;
    }
    if (status < 0 && i + 1u < len) {
        dst[i++] = '-';
    }
    while (n > 0u && i + 1u < len) {
        dst[i++] = digits[--n];
    }
    dst[i] = '\0';
}

/* Marks the arena regions that hold constant tensors; false on a descriptor naming no region. */
bool constant_regions(bool (&constant)[AOT(num_arena_buffers)]) {
    for (bool &c : constant) {
        c = false;
    }
    for (uint32_t i = 0u; i < AOT(num_tensors); ++i) {
        const AOT(tensor_descriptor_t) &d = AOT(tensor_descriptors)[i];
        if (static_cast<uint32_t>(d.region) >= AOT(num_arena_buffers)) {
            return false;
        }
        if (d.type == AOT(tensor_type_constant)) {
            constant[d.region] = true;
        }
    }
    return true;
}

#if NSX_FB_SELFTEST
/* Element i of the self-test input (selftest_value() in tools/selftest_ref.py). */
int8_t selftest_value(uint32_t i) {
    uint32_t x = i * 0x9E3779B1u;
    x ^= x >> 15;
    x *= 0x85EBCA77u;
    x ^= x >> 13;
    return static_cast<int8_t>(static_cast<uint8_t>(x >> 24));
}

#if NSX_FB_V2_STEM
int selftest_gather(void *, int32_t oy, int32_t ox, int32_t kh, int32_t kw, int8_t *dst) {
    if (oy < 0 || ox < 0 || kh != FBV2_STEM_KH || kw != FBV2_STEM_KW || oy >= FBV2_STEM_OUT_H || ox >= FBV2_STEM_OUT_W) {
        return -1;
    }
    const uint32_t row = static_cast<uint32_t>(kw) * kInC;
    for (uint32_t r = 0u; r < static_cast<uint32_t>(kh); ++r) {
        const uint32_t base = ((static_cast<uint32_t>(oy) * kh + r) * kInW + static_cast<uint32_t>(ox) * kw) * kInC;
        for (uint32_t j = 0u; j < row; ++j) {
            dst[r * row + j] = selftest_value(base + j);
        }
    }
    return 0;
}
#endif
#endif

}  // namespace

#if NSX_FB_V2_STEM
/* The stem's patches come from gather() (the camera frame) for the next invoke(); the model has no full-size input
 * tensor to fill instead. */
bool fast_conv_bind_input(const void *, FastConvGather gather, void *ctx) {
    if (gather == nullptr) {
        return false;
    }
    g_bind = {gather, ctx, false};
    return true;
}

/* True once an invoke() handed the binding to the stem (whether or not its gather then succeeded). */
bool fast_conv_unbind_input() {
    const bool used = g_bind.used;
    g_bind = {nullptr, nullptr, false};
    return used;
}
#else
/* The compiled DCT model reads its input tensor directly; there is no stem to fuse. */
bool fast_conv_bind_input(const void *, FastConvGather, void *) {
    return false;
}

bool fast_conv_unbind_input() {
    return false;
}
#endif

ModelRunner::ModelRunner(OpHook *hook) : hook_(hook), loaded_(false), input_{}, output_{}, last_error_{} {}

void ModelRunner::unload() {
    loaded_ = false;
    input_ = ModelInput{};
    output_ = ModelOutput{};
}

ModelStatus ModelRunner::load() {
    unload();
    last_error_[0] = '\0';
    std::memset(&g_ctx, 0, sizeof(g_ctx));
    g_ctx.callback = op_callback;
    g_ctx.user_data = hook_;
    const int32_t status = AOT(model_init)(&g_ctx);
    if (status != AOT(status_ok)) {
        set_error(last_error_, sizeof(last_error_), "heliaAOT model_init status ", status);
        return ModelStatus::kArena;
    }
    const AOT(tensor_io_t) &in = g_ctx.inputs[0];
    const AOT(tensor_io_t) &out = g_ctx.outputs[0];
#if NSX_FB_V2_STEM
    /* The stem writes the body's input with the quantization of the full model's stem output. */
    const bool quant_ok = in.zero_point == FBV2_STEM_OUTPUT_ZERO_POINT && in.scale == FBV2_STEM_OUTPUT_SCALE;
#else
    const bool quant_ok = true;
#endif
    if (in.data == nullptr || in.size != AOT(input_0_nbytes) || reinterpret_cast<uintptr_t>(in.data) % 4u != 0u ||
        !quant_ok) {
        std::strncpy(last_error_, "model input tensor not as compiled", sizeof(last_error_) - 1u);
        return ModelStatus::kInputContract;
    }
    if (out.data == nullptr || out.size != AOT(output_0_nbytes)) {
        std::strncpy(last_error_, "model output tensor not as compiled", sizeof(last_error_) - 1u);
        return ModelStatus::kOutputContract;
    }
#if NSX_FB_V2_STEM
    /* Only the stem reads the camera-facing input, through the gather bound for each frame: no tensor to fill. */
    input_ = {kInW, kInH, kInC, NSXV_DTYPE_INT8, FBV2_STEM_INPUT_SCALE, FBV2_STEM_INPUT_ZERO_POINT, nullptr, 0u};
#else
    input_ = {kInW, kInH, kInC, NSXV_DTYPE_INT8, in.scale, in.zero_point, in.data, static_cast<uint32_t>(in.size)};
#endif
    output_ = {NSXV_DTYPE_INT8, 4u, {1u, kOutH, kOutW, 1u}, out.scale, out.zero_point,
               static_cast<uint32_t>(out.size), out.data};
    loaded_ = true;
    return ModelStatus::kOk;
}

ModelStatus ModelRunner::invoke() {
    if (!loaded_) {
        return ModelStatus::kNotLoaded;
    }
#if NSX_FB_V2_STEM
    if (g_bind.gather == nullptr) {
        std::strncpy(last_error_, "stem input not bound", sizeof(last_error_) - 1u);
        return ModelStatus::kInvoke;
    }
    g_bind.used = true;
    if (hook_ != nullptr) {
        hook_->op_begin();
    }
    const int stem = nn_patchconv_s8(&kStem, nullptr, fbv2_stem_filter, fbv2_stem_bias, fbv2_stem_mult,
                                     fbv2_stem_shift, g_patch, static_cast<int8_t *>(g_ctx.inputs[0].data),
                                     g_bind.gather, g_bind.ctx);
    if (hook_ != nullptr) {
        hook_->op_end();
    }
    if (stem != 0) {
        std::strncpy(last_error_, "stem failed (input gather)", sizeof(last_error_) - 1u);
        return ModelStatus::kInvoke;
    }
#endif
    const int32_t status = AOT(model_run)(&g_ctx);
    if (status != AOT(status_ok)) {
        set_error(last_error_, sizeof(last_error_), "heliaAOT model_run status ", status);
        return ModelStatus::kInvoke;
    }
    return ModelStatus::kOk;
}

#if NSX_FB_SELFTEST
bool ModelRunner::self_test() {
    g_fb_selftest_result = 2u;
    if (!loaded_ || output_.bytes != NSX_FB_SELFTEST_BYTES) {
        std::strncpy(last_error_, "self-test: model not loaded or output size differs", sizeof(last_error_) - 1u);
        return false;
    }
    /* No operator hook: the camera is not running yet. */
    OpHook *hook = hook_;
    hook_ = nullptr;
    g_ctx.user_data = nullptr;
#if NSX_FB_V2_STEM
    g_bind = {selftest_gather, nullptr, false};
#else
    int8_t *in = static_cast<int8_t *>(g_ctx.inputs[0].data);
    for (uint32_t i = 0u; i < AOT(input_0_nbytes); ++i) {
        in[i] = selftest_value(i);
    }
#endif
    const ModelStatus status = invoke();
#if NSX_FB_V2_STEM
    g_bind = {nullptr, nullptr, false};
#endif
    hook_ = hook;
    g_ctx.user_data = hook;
    if (status != ModelStatus::kOk) {
        return false;
    }
    const uint32_t crc = nsxv_crc32(output_.data, output_.bytes);
    g_fb_selftest_crc = crc;
    if (crc != NSX_FB_SELFTEST_CRC32) {
        std::strncpy(last_error_, "self-test: output differs from the LiteRT reference", sizeof(last_error_) - 1u);
        return false;
    }
    g_fb_selftest_result = 1u;
    return true;
}
#endif

bool ModelRunner::output(uint32_t index, ModelOutput *out) const {
    if (out == nullptr || !loaded_ || index != 0u) {
        return false;
    }
    *out = output_;
    return true;
}

bool ModelRunner::weights_crc(uint32_t *bytes, uint32_t *crc) const {
    if (bytes == nullptr || crc == nullptr || !loaded_) {
        return false;
    }
    bool constant[AOT(num_arena_buffers)];
    if (!constant_regions(constant)) {
        return false;
    }
    uint32_t total = 0u;
    uint32_t c = nsxv_crc32_begin();
    for (uint32_t r = 0u; r < AOT(num_arena_buffers); ++r) {
        if (!constant[r]) {
            continue;
        }
        const size_t size = AOT(arena_sizes)[r];
        if (g_ctx.arena_buffers == nullptr || g_ctx.arena_buffers[r] == nullptr || size > UINT32_MAX - total) {
            return false;
        }
        c = nsxv_crc32_update(c, g_ctx.arena_buffers[r], size);
        total += static_cast<uint32_t>(size);
    }
#if NSX_FB_V2_STEM
    for (size_t i = 0u; i < sizeof(kStemTables) / sizeof(kStemTables[0]); ++i) {
        if (kStemTableBytes[i] > UINT32_MAX - total) {
            return false;
        }
        c = nsxv_crc32_update(c, kStemTables[i], kStemTableBytes[i]);
        total += static_cast<uint32_t>(kStemTableBytes[i]);
    }
#endif
    *bytes = total;
    *crc = nsxv_crc32_end(c);
    return true;
}

uint32_t ModelRunner::arena_used() const {
    bool constant[AOT(num_arena_buffers)];
    if (!constant_regions(constant)) {
        return 0u;
    }
    size_t total = 0u;
    for (uint32_t r = 0u; r < AOT(num_arena_buffers); ++r) {
        total += constant[r] ? 0u : AOT(arena_sizes)[r];
    }
#if NSX_FB_V2_STEM
    total += sizeof(g_patch);
#endif
    return static_cast<uint32_t>(total);
}

bool ModelRunner::input_feeds_only_first_conv() const {
    return loaded_ && NSX_FB_V2_STEM;
}
