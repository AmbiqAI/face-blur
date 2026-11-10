#include "weight_stage.h"

#include <cstring>

#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace {

#ifndef NSX_FB_WEIGHT_POOL_BYTES
#define NSX_FB_WEIGHT_POOL_BYTES (48u * 1024u)
#endif
/* 0 disables staging (weights stay in NVM), for parts whose TCM holds the tensor arena instead. */
constexpr size_t kPoolBytes = NSX_FB_WEIGHT_POOL_BYTES;
constexpr size_t kAlign = 16u;
constexpr int kWeightsInput = 1;
constexpr int kMaxWrapped = 4;

uint8_t g_pool[kPoolBytes != 0u ? kPoolBytes : 1u] __attribute__((aligned(16)));
size_t g_used = 0u;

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
        if (weights != nullptr) {
            TfLiteEvalTensor *eval = const_cast<TfLiteEvalTensor *>(
                tflite::micro::GetEvalInput(context, node, kWeightsInput));
            const size_t bytes = weights->bytes;
            if (eval != nullptr && eval->data.data != nullptr &&
                weights->allocation_type == kTfLiteMmapRo && bytes > 0u) {
                void *copy = weight_stage_alloc(bytes);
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

void weight_stage_reset() {
    g_used = 0u;
}

void *weight_stage_alloc(size_t bytes) {
    if (bytes == 0u || bytes > kPoolBytes) {
        return nullptr;
    }
    const size_t start = (g_used + kAlign - 1u) & ~(kAlign - 1u);
    if (start + bytes > kPoolBytes) {
        return nullptr;
    }
    g_used = start + bytes;
    return g_pool + start;
}

size_t weight_stage_used() {
    return g_used;
}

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
