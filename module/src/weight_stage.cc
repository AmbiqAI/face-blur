#include "weight_stage.h"

#include <cstring>

#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace {

constexpr int kWeightsInput = 1;
constexpr int kMaxWrapped = 4;

struct Wrapped {
    TFLMRegistration stock;
    bool used;
};
Wrapped g_wrapped[kMaxWrapped] = {};

template <int kSlot>
TfLiteStatus Prepare(TfLiteContext *context, TfLiteNode *node) {
    TF_LITE_ENSURE(context, g_wrapped[kSlot].used);
    if (node->inputs != nullptr && node->inputs->size > kWeightsInput &&
        node->inputs->data[kWeightsInput] >= 0) {
        tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
        TfLiteTensor *weights = micro_context->AllocateTempInputTensor(node, kWeightsInput);
        TfLiteTensor *output = micro_context->AllocateTempOutputTensor(node, 0);
        uint32_t positions = 0u;
        if (output != nullptr && output->dims != nullptr && output->dims->size == 4) {
            positions = static_cast<uint32_t>(output->dims->data[1]) * static_cast<uint32_t>(output->dims->data[2]);
        }
        if (output != nullptr) {
            micro_context->DeallocateTempTfLiteTensor(output);
        }
        if (weights != nullptr) {
            TfLiteEvalTensor *eval = const_cast<TfLiteEvalTensor *>(
                tflite::micro::GetEvalInput(context, node, kWeightsInput));
            const size_t bytes = weights->bytes;
            if (eval != nullptr && eval->data.data != nullptr &&
                weights->allocation_type == kTfLiteMmapRo && bytes > 0u) {
                void *copy = weight_stage_alloc_for(bytes, positions);
                if (copy != nullptr) {
                    std::memcpy(copy, eval->data.data, bytes);
                    eval->data.data = copy;
                }
            }
            micro_context->DeallocateTempTfLiteTensor(weights);
        }
    }
    return g_wrapped[kSlot].stock.prepare != nullptr
               ? g_wrapped[kSlot].stock.prepare(context, node)
               : kTfLiteOk;
}

TfLiteStatus (*const kPrepare[kMaxWrapped])(TfLiteContext *, TfLiteNode *) = {
    Prepare<0>, Prepare<1>, Prepare<2>, Prepare<3>};

}  // namespace

TFLMRegistration Register_STAGED(TFLMRegistration stock) {
    for (int slot = 0; slot < kMaxWrapped; ++slot) {
        if (!g_wrapped[slot].used) {
            g_wrapped[slot] = {stock, true};
            TFLMRegistration registration = stock;
            registration.prepare = kPrepare[slot];
            return registration;
        }
    }
    return stock;
}
