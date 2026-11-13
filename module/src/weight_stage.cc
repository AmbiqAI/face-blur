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

/* Layers below this many output positions keep weights larger than kLowResMaxBytes in NVM. */
constexpr uint32_t kMinPositions = 256u;
constexpr size_t kLowResMaxBytes = 16u * 1024u;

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

extern "C" {
/* SWD: weight bytes staged into DTCM, kept in NVM by the benefit rule, and refused for lack of space. */
volatile uint32_t g_ws_staged_bytes = 0u;
volatile uint32_t g_ws_skipped_bytes = 0u;
volatile uint32_t g_ws_nospace_bytes = 0u;
}

void weight_stage_reset() {
    g_used = 0u;
    g_ws_staged_bytes = 0u;
    g_ws_skipped_bytes = 0u;
    g_ws_nospace_bytes = 0u;
}

void *weight_stage_alloc(size_t bytes) {
    if (bytes == 0u || bytes > kPoolBytes) {
        return nullptr;
    }
    const size_t start = (g_used + kAlign - 1u) & ~(kAlign - 1u);
    if (start + bytes > kPoolBytes) {
        g_ws_nospace_bytes = g_ws_nospace_bytes + static_cast<uint32_t>(bytes);
        return nullptr;
    }
    g_used = start + bytes;
    g_ws_staged_bytes = g_ws_staged_bytes + static_cast<uint32_t>(bytes);
    return g_pool + start;
}

void *weight_stage_alloc_for(size_t bytes, uint32_t output_positions) {
    if (output_positions < kMinPositions && bytes > kLowResMaxBytes) {
        g_ws_skipped_bytes = g_ws_skipped_bytes + static_cast<uint32_t>(bytes);
        return nullptr;
    }
    return weight_stage_alloc(bytes);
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
