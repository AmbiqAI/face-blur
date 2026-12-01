#pragma once
/* Host stand-in for the heliaAOT runner, with a controllable segmenter output. */
#include <cstddef>
#include <cstdint>

#include "face_blur_types.h"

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

class OpHook {
public:
    virtual void op_begin() = 0;
    virtual void op_end() = 0;

protected:
    ~OpHook() = default;
};

/* Test controls. */
extern ModelStatus g_stub_load_status;
extern ModelStatus g_stub_invoke_status;
extern int8_t g_stub_output_value;
extern int g_stub_output_face; /* nonzero: a high-score square in the mask centre */
extern uint16_t g_stub_size;
extern bool g_stub_feeds_first_conv;
extern int g_stub_invokes;
extern bool g_stub_weights_ok; /* false: weights_crc() cannot read the weights */
extern bool g_stub_no_input_tensor; /* true: like the pixel model's runner, no input tensor (the stem gathers) */

class ModelRunner {
public:
    explicit ModelRunner(OpHook *) {}
    ModelStatus load();
    void unload() { loaded_ = false; }
    bool loaded() const { return loaded_; }
    ModelStatus invoke();
    const ModelInput &input() const {
        if (!g_stub_no_input_tensor) {
            return input_;
        }
        static ModelInput none;
        none = input_;
        none.data = nullptr;
        none.bytes = 0u;
        return none;
    }
    uint32_t output_count() const { return loaded_ ? 1u : 0u; }
    bool output(uint32_t index, ModelOutput *out) const;
    bool weights_crc(uint32_t *bytes, uint32_t *crc) const;
    uint32_t arena_used() const { return 1234u; }
    const char *last_error() const { return "stub"; }
    bool input_feeds_only_first_conv() const { return g_stub_feeds_first_conv; }

private:
    bool loaded_ = false;
    ModelInput input_{};
};
