#pragma once

#include <cstddef>
#include <cstdint>

#include "face_blur_types.h"

/* Description of one model output tensor as the host sees it. */
struct ModelOutput {
    nsxv_dtype_t dtype;
    uint8_t rank;
    uint16_t dims[NSXV_OUTPUT_MAX_RANK];
    float scale;
    int32_t zero_point;
    uint32_t bytes;
    const void *data;
};

struct ModelInput {
    uint16_t width;
    uint16_t height;
    uint8_t channels;
    nsxv_dtype_t dtype;
    float scale;
    int32_t zero_point;
    void *data;
    uint32_t bytes;
};

enum class ModelStatus : uint8_t {
    kOk = 0,
    kNullModel,
    kSchema,
    kArena,
    kInputContract,
    kOutputContract,
    kNotLoaded,
    kInvoke,
};

/* Called around every operator while the model runs (services the camera and USB during long inferences). */
class OpHook {
public:
    virtual void op_begin() = 0;
    virtual void op_end() = 0;

protected:
    ~OpHook() = default;
};

/*
 * Runs the heliaAOT-compiled model of this build (the DCT or the pixel model). Its arenas are static, so the
 * runner owns no memory. A hook, if given, is called at every operator boundary. The pixel model's stem runs in
 * the runner, fed by the gather bound with fast_conv_bind_input(); invoke() fails without one.
 */
class ModelRunner {
public:
    explicit ModelRunner(OpHook *hook);

    /* Initializes the model. On failure the runner is left unloaded and last_error() says why. */
    ModelStatus load();
    void unload();
    bool loaded() const { return loaded_; }

    ModelStatus invoke();

    const ModelInput &input() const { return input_; }
    uint32_t output_count() const { return loaded_ ? 1u : 0u; }
    /* Fills `out` for output `index`; false if out of range or not loaded. */
    bool output(uint32_t index, ModelOutput *out) const;
    /* Size and CRC32 of the constant weights as the kernels read them (staged DTCM copies included), in the
     * order of the module's arena regions; false when not loaded. The caller compares them with the build's. */
    bool weights_crc(uint32_t *bytes, uint32_t *crc) const;
    /* Bytes of the model's writable arenas (all regions that hold no constants). */
    uint32_t arena_used() const;
    const char *last_error() const { return last_error_; }
#if NSX_FB_SELFTEST
    /* Runs the model on the self-test input and compares its output CRC with LiteRT's (selftest_expected.h);
     * false, with last_error(), on a mismatch or an error. The model's input and output are overwritten. */
    bool self_test();
#endif
    /* True when the model's input is read only by its stem, so fast_conv_bind_input() can feed it from the frame:
     * the pixel model, whose stem this runner runs itself (and which then has no input tensor to fill). */
    bool input_feeds_only_first_conv() const;

private:
    OpHook *hook_;
    bool loaded_;
    ModelInput input_;
    ModelOutput output_;
    char last_error_[96];
};
