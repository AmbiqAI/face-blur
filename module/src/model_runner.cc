#include "model_runner.h"

#include <cstring>
#include <new>

#include "weight_stage.h"
#include "fast_conv.h"
#include "fast_dwconv.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

/* face_blur_soft256 (and the older seg192/seg256 segmenters) use CONV_2D, DEPTHWISE_CONV_2D and
 * DEPTH_TO_SPACE; the v2 soft model adds one CONCATENATION (decoder skip connection). */
constexpr int kOpCount = 4;

tflite::MicroMutableOpResolver<kOpCount> &resolver() {
    static tflite::MicroMutableOpResolver<kOpCount> instance;
    static bool initialized = false;
    if (!initialized) {
#if defined(__ARM_FEATURE_MVE)
        instance.AddConv2D(Register_FAST_CONV_2D(Register_STAGED(tflite::Register_CONV_2D())));
#else
        instance.AddConv2D(Register_STAGED(tflite::Register_CONV_2D()));
#endif
        instance.AddDepthToSpace();
        instance.AddConcatenation();
#if defined(__ARM_FEATURE_MVE)
        instance.AddDepthwiseConv2D(Register_FAST_DEPTHWISE_CONV_2D());
#else
        instance.AddDepthwiseConv2D(Register_STAGED(tflite::Register_DEPTHWISE_CONV_2D()));
#endif
        initialized = true;
    }
    return instance;
}

bool to_dtype(TfLiteType type, nsxv_dtype_t *out) {
    switch (type) {
    case kTfLiteInt8: *out = NSXV_DTYPE_INT8; return true;
    case kTfLiteUInt8: *out = NSXV_DTYPE_UINT8; return true;
    case kTfLiteFloat32: *out = NSXV_DTYPE_FLOAT32; return true;
    case kTfLiteInt32: *out = NSXV_DTYPE_INT32; return true;
    default: return false;
    }
}

}  // namespace

ModelRunner::ModelRunner(uint8_t *arena, size_t arena_bytes, uint8_t *fallback_arena,
                         size_t fallback_arena_bytes, tflite::MicroProfilerInterface *hook)
    : model_(nullptr), arena_(arena), arena_bytes_(arena_bytes), fallback_arena_(fallback_arena),
      fallback_arena_bytes_(fallback_arena_bytes), active_arena_(arena), hook_(hook),
      interpreter_(nullptr),
      input_{}, outputs_{}, output_count_(0u), arena_used_(0u), last_error_{} {
    static_assert(sizeof(interpreter_storage_) >= sizeof(tflite::MicroInterpreter),
                  "interpreter storage too small");
}

void ModelRunner::unload() {
    if (interpreter_ != nullptr) {
        static_cast<tflite::MicroInterpreter *>(interpreter_)->~MicroInterpreter();
        interpreter_ = nullptr;
    }
    model_ = nullptr;
    input_ = ModelInput{};
    output_count_ = 0u;
    arena_used_ = 0u;
}

ModelStatus ModelRunner::load(const uint8_t *model_bytes, size_t model_size) {
    unload();
    last_error_[0] = '\0';
    if (model_bytes == nullptr || model_size < 16u || arena_ == nullptr) {
        return ModelStatus::kNullModel;
    }
    static bool target_initialized = false;
    if (!target_initialized) {
        tflite::InitializeTarget();
        target_initialized = true;
    }
    const tflite::Model *model = tflite::GetModel(model_bytes);
    if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
        return ModelStatus::kSchema;
    }
    model_ = model;
    /* Try the primary (DTCM) arena first, then the fallback. Left over from
     * a previous model, an arena could alias stale persistent allocations;
     * TFLM expects a clean buffer. */
    uint8_t *const arenas[2] = {arena_, fallback_arena_};
    const size_t arena_sizes[2] = {arena_bytes_, fallback_arena_bytes_};
    bool allocated = false;
    for (int attempt = 0; attempt < 2 && !allocated; ++attempt) {
        if (arenas[attempt] == nullptr || arena_sizes[attempt] == 0u) {
            continue;
        }
        std::memset(arenas[attempt], 0, arena_sizes[attempt]);
        weight_stage_reset();
        auto *interpreter = new (interpreter_storage_) tflite::MicroInterpreter(
            model, resolver(), arenas[attempt], arena_sizes[attempt], nullptr, hook_);
        interpreter_ = interpreter;
        active_arena_ = arenas[attempt];
        allocated = interpreter->AllocateTensors() == kTfLiteOk;
        if (!allocated) {
            interpreter->~MicroInterpreter();
            interpreter_ = nullptr;
        }
    }
    if (!allocated) {
        unload();
        return ModelStatus::kArena;
    }
    arena_used_ = static_cast<uint32_t>(
        static_cast<tflite::MicroInterpreter *>(interpreter_)->arena_used_bytes());
    if (!describe_input()) {
        unload();
        return ModelStatus::kInputContract;
    }
    if (!describe_outputs()) {
        unload();
        return ModelStatus::kOutputContract;
    }
    return ModelStatus::kOk;
}

bool ModelRunner::describe_input() {
    auto *interpreter = static_cast<tflite::MicroInterpreter *>(interpreter_);
    if (interpreter->inputs_size() != 1u) {
        std::strncpy(last_error_, "model must have one input", sizeof(last_error_) - 1u);
        return false;
    }
    TfLiteTensor *tensor = interpreter->input(0);
    if (tensor == nullptr || tensor->dims == nullptr || tensor->dims->size != 4 ||
        tensor->dims->data[0] != 1) {
        std::strncpy(last_error_, "input must be [1,H,W,C]", sizeof(last_error_) - 1u);
        return false;
    }
    const int height = tensor->dims->data[1];
    const int width = tensor->dims->data[2];
    const int channels = tensor->dims->data[3];
    nsxv_dtype_t dtype;
    if (!to_dtype(tensor->type, &dtype) || dtype == NSXV_DTYPE_INT32 ||
        width <= 0 || height <= 0 ||
        width > static_cast<int>(NSXV_INPUT_MAX_DIM) ||
        height > static_cast<int>(NSXV_INPUT_MAX_DIM) ||
        (channels != 1 && channels != 3)) {
        std::strncpy(last_error_, "unsupported input size or type", sizeof(last_error_) - 1u);
        return false;
    }
    input_.width = static_cast<uint16_t>(width);
    input_.height = static_cast<uint16_t>(height);
    input_.channels = static_cast<uint8_t>(channels);
    input_.dtype = dtype;
    input_.scale = tensor->params.scale;
    input_.zero_point = tensor->params.zero_point;
    input_.data = tensor->data.raw;
    input_.bytes = static_cast<uint32_t>(tensor->bytes);
    return input_.data != nullptr;
}

bool ModelRunner::describe_outputs() {
    auto *interpreter = static_cast<tflite::MicroInterpreter *>(interpreter_);
    const size_t count = interpreter->outputs_size();
    if (count == 0u || count > NSXV_OUTPUT_MAX_COUNT) {
        std::strncpy(last_error_, "unsupported output count", sizeof(last_error_) - 1u);
        return false;
    }
    for (size_t i = 0u; i < count; ++i) {
        TfLiteTensor *tensor = interpreter->output(i);
        ModelOutput &out = outputs_[i];
        if (tensor == nullptr || tensor->dims == nullptr || tensor->dims->size < 1 ||
            tensor->dims->size > static_cast<int>(NSXV_OUTPUT_MAX_RANK) ||
            !to_dtype(tensor->type, &out.dtype) || tensor->data.raw == nullptr) {
            std::strncpy(last_error_, "unsupported output tensor", sizeof(last_error_) - 1u);
            return false;
        }
        out.rank = static_cast<uint8_t>(tensor->dims->size);
        std::memset(out.dims, 0, sizeof(out.dims));
        for (int d = 0; d < tensor->dims->size; ++d) {
            const int dim = tensor->dims->data[d];
            if (dim <= 0 || dim > 0xFFFF) {
                std::strncpy(last_error_, "output dimension out of range", sizeof(last_error_) - 1u);
                return false;
            }
            out.dims[d] = static_cast<uint16_t>(dim);
        }
        out.scale = tensor->params.scale;
        out.zero_point = tensor->params.zero_point;
        out.bytes = static_cast<uint32_t>(tensor->bytes);
        out.data = tensor->data.raw;
    }
    output_count_ = static_cast<uint32_t>(count);
    return true;
}

bool ModelRunner::input_feeds_only_first_conv() const {
    if (interpreter_ == nullptr || model_ == nullptr) {
        return false;
    }
    const auto *model = static_cast<const tflite::Model *>(model_);
    if (model->subgraphs() == nullptr || model->subgraphs()->size() != 1u || model->operator_codes() == nullptr) {
        return false;
    }
    const tflite::SubGraph *sg = model->subgraphs()->Get(0);
    if (sg->inputs() == nullptr || sg->inputs()->size() != 1u || sg->operators() == nullptr ||
        sg->operators()->size() == 0u) {
        return false;
    }
    const int32_t input = sg->inputs()->Get(0);
    for (uint32_t i = 0u; i < sg->operators()->size(); ++i) {
        const tflite::Operator *op = sg->operators()->Get(i);
        if (op->inputs() == nullptr) {
            continue;
        }
        for (uint32_t j = 0u; j < op->inputs()->size(); ++j) {
            if (op->inputs()->Get(j) == input && (i != 0u || j != 0u)) {
                return false;
            }
        }
    }
    const tflite::Operator *first = sg->operators()->Get(0);
    if (first->inputs() == nullptr || first->inputs()->size() == 0u || first->inputs()->Get(0) != input ||
        first->opcode_index() >= model->operator_codes()->size()) {
        return false;
    }
    return tflite::micro::GetBuiltinCode(model->operator_codes()->Get(first->opcode_index())) ==
           tflite::BuiltinOperator_CONV_2D;
}

ModelStatus ModelRunner::invoke() {
    if (interpreter_ == nullptr) {
        return ModelStatus::kNotLoaded;
    }
    auto *interpreter = static_cast<tflite::MicroInterpreter *>(interpreter_);
    if (interpreter->Invoke() != kTfLiteOk) {
        return ModelStatus::kInvoke;
    }
    return ModelStatus::kOk;
}

bool ModelRunner::output(uint32_t index, ModelOutput *out) const {
    if (out == nullptr || interpreter_ == nullptr || index >= output_count_) {
        return false;
    }
    *out = outputs_[index];
    return true;
}
