#pragma once
/* Host stand-in for the TFLM runner, with a controllable segmenter output. */
#include <cstddef>
#include <cstdint>

#include "face_blur_types.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"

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
    uint16_t width, height;
    uint8_t channels;
    nsxv_dtype_t dtype;
    float scale;
    int32_t zero_point;
    void *data;
    uint32_t bytes;
};
enum class ModelStatus : uint8_t { kOk = 0, kNullModel, kSchema, kArena, kInputContract, kOutputContract, kNotLoaded, kInvoke };

/* Test controls. */
extern ModelStatus g_stub_load_status;
extern ModelStatus g_stub_invoke_status;
extern int8_t g_stub_output_value;
extern int g_stub_output_face; /* nonzero: a high-score square in the mask centre */
extern uint16_t g_stub_size;
extern bool g_stub_feeds_first_conv;
extern int g_stub_invokes;

class ModelRunner {
public:
    ModelRunner(uint8_t *, size_t, uint8_t *, size_t, tflite::MicroProfilerInterface *) {}
    ModelStatus load(const uint8_t *, size_t);
    void unload() { loaded_ = false; }
    bool loaded() const { return loaded_; }
    ModelStatus invoke();
    const ModelInput &input() const { return input_; }
    uint32_t output_count() const { return loaded_ ? 1u : 0u; }
    bool output(uint32_t index, ModelOutput *out) const;
    uint32_t arena_used() const { return 1234u; }
    bool arena_is_primary() const { return true; }
    const char *last_error() const { return "stub"; }
    bool input_feeds_only_first_conv() const { return g_stub_feeds_first_conv; }

private:
    bool loaded_ = false;
    ModelInput input_{};
};
