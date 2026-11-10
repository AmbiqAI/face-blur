#pragma once

#include <cstddef>
#include <cstdint>

#include "face_blur_types.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"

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

/*
 * Owns the TFLM interpreter over a caller-provided model. The model bytes
 * must stay valid and unchanged while loaded. A profiler hook, if given, is
 * invoked at every op boundary (used to service the camera and USB during
 * long inferences).
 */
class ModelRunner {
public:
    /* The primary arena is tried first (DTCM); models that do not fit fall
     * back to the secondary one (SSRAM). */
    ModelRunner(uint8_t *arena, size_t arena_bytes, uint8_t *fallback_arena,
                size_t fallback_arena_bytes, tflite::MicroProfilerInterface *hook);

    /* Replaces any loaded model. On failure the runner is left unloaded and
     * last_error() names the TFLM message when there is one. */
    ModelStatus load(const uint8_t *model, size_t model_bytes);
    void unload();
    bool loaded() const { return interpreter_ != nullptr; }

    ModelStatus invoke();

    const ModelInput &input() const { return input_; }
    uint32_t output_count() const { return output_count_; }
    /* Refreshes data pointers/bytes for output `index`; false if out of range. */
    bool output(uint32_t index, ModelOutput *out) const;
    uint32_t arena_used() const { return arena_used_; }
    bool arena_is_primary() const { return active_arena_ == arena_; }
    const char *last_error() const { return last_error_; }
    /* The model input is read by exactly one operator, the first, and it is a CONV_2D. */
    bool input_feeds_only_first_conv() const;

private:
    bool describe_input();
    bool describe_outputs();

    const void *model_;
    uint8_t *arena_;
    size_t arena_bytes_;
    uint8_t *fallback_arena_;
    size_t fallback_arena_bytes_;
    uint8_t *active_arena_;
    tflite::MicroProfilerInterface *hook_;
    alignas(16) uint8_t interpreter_storage_[1024];
    void *interpreter_;
    ModelInput input_;
    ModelOutput outputs_[NSXV_OUTPUT_MAX_COUNT];
    uint32_t output_count_;
    uint32_t arena_used_;
    char last_error_[128];
};
