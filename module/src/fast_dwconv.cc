#if defined(__ARM_FEATURE_MVE)
/*
 * DEPTHWISE_CONV_2D registration that routes 3x3 int8 layers (depth
 * multiplier 1, or a single input channel) to nn_dwconv3x3_s8 and everything
 * else to the stock kernel. Weights are prepared once at Prepare; the kernel
 * pads three input rows at a time into a small ring (DTCM when it fits).
 */
#include "fast_dwconv.h"

#include <cstring>

#include "nn_kernels.h"
#include "weight_stage.h"
#include "tensorflow/lite/micro/c/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

#ifndef NSX_FB_DW_CHECK
#define NSX_FB_DW_CHECK 0
#endif

extern "C" {
/* Debug over SWD, NSX_FB_DW_CHECK builds only: 1 = also run the stock kernel and count differing bytes. */
volatile uint32_t g_fast_dw_check = 0u;
volatile uint32_t g_fast_dw_mismatch = 0u;
volatile uint32_t g_fast_dw_layers = 0u;
volatile uint32_t g_fast_dw_checked = 0u;
}

namespace {

constexpr int kKernelSize = 3;

#ifndef NSX_FB_DW_TCM_SCRATCH_BYTES
#define NSX_FB_DW_TCM_SCRATCH_BYTES 0u
#endif
/* Parts whose arena is in shared SRAM: the padded-row ring of layers that fit is built in DTCM
 * (default .bss) instead of the arena scratch, so the 3x3 window loads hit tightly coupled memory. */
constexpr size_t kTcmScratchBytes = NSX_FB_DW_TCM_SCRATCH_BYTES;
int8_t g_tcm_scratch[kTcmScratchBytes != 0u ? kTcmScratchBytes : 16u] __attribute__((aligned(16)));

struct FastDwData {
    void *stock;
    bool fast;
    nn_dwconv3x3_params_t params;
    nn_dwconv3x3_weights_t weights;
    int scratch_index;   /* ring, when it does not fit the DTCM scratch */
    size_t scratch_bytes;
    int check_index;     /* NSX_FB_DW_CHECK: output-sized buffer for the stock-kernel comparison, else -1 */
};

TFLMRegistration g_stock;

TfLiteStatus RunStock(TfLiteContext *context, TfLiteNode *node) {
    FastDwData *data = static_cast<FastDwData *>(node->user_data);
    node->user_data = data->stock;
    const TfLiteStatus status = g_stock.invoke(context, node);
    node->user_data = data;
    return status;
}

void *Init(TfLiteContext *context, const char *buffer, size_t length) {
    auto *data = static_cast<FastDwData *>(
        context->AllocatePersistentBuffer(context, sizeof(FastDwData)));
    if (data == nullptr) {
        return nullptr;
    }
    std::memset(data, 0, sizeof(*data));
    data->stock = g_stock.init != nullptr ? g_stock.init(context, buffer, length)
                                          : nullptr;
    return data;
}

template <typename T>
T *Persistent(TfLiteContext *context, size_t bytes) {
    return static_cast<T *>(context->AllocatePersistentBuffer(context, bytes));
}

/* Weights and tables: DTCM pool first, arena otherwise. */
template <typename T>
T *Staged(TfLiteContext *context, size_t bytes, uint32_t positions) {
    void *pool = weight_stage_alloc_for(bytes, positions);
    return pool != nullptr ? static_cast<T *>(pool) : Persistent<T>(context, bytes);
}

TfLiteStatus Prepare(TfLiteContext *context, TfLiteNode *node) {
    TF_LITE_ENSURE(context, node->user_data != nullptr);
    TF_LITE_ENSURE(context, node->builtin_data != nullptr);
    FastDwData *data = static_cast<FastDwData *>(node->user_data);
    node->user_data = data->stock;
    const TfLiteStatus stock_status = g_stock.prepare(context, node);
    node->user_data = data;
    TF_LITE_ENSURE_STATUS(stock_status);

    const auto &params =
        *static_cast<const TfLiteDepthwiseConvParams *>(node->builtin_data);
    tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
    TfLiteTensor *input = micro_context->AllocateTempInputTensor(
        node, tflite::kDepthwiseConvInputTensor);
    TfLiteTensor *filter = micro_context->AllocateTempInputTensor(
        node, tflite::kDepthwiseConvWeightsTensor);
    TfLiteTensor *bias = micro_context->AllocateTempInputTensor(
        node, tflite::kDepthwiseConvBiasTensor);
    TfLiteTensor *output = micro_context->AllocateTempOutputTensor(
        node, tflite::kDepthwiseConvOutputTensor);
    TF_LITE_ENSURE(context, input != nullptr && filter != nullptr && output != nullptr);

    const int out_c = tflite::SizeOfDimension(output, 3);
    const int in_c = tflite::SizeOfDimension(input, 3);
    const auto *quant =
        static_cast<const TfLiteAffineQuantization *>(filter->quantization.params);
    data->fast =
        input->type == kTfLiteInt8 && filter->type == kTfLiteInt8 &&
        output->type == kTfLiteInt8 && bias != nullptr && bias->type == kTfLiteInt32 &&
        filter->quantization.type == kTfLiteAffineQuantization && quant != nullptr &&
        quant->scale != nullptr && quant->scale->size == out_c &&
        tflite::SizeOfDimension(filter, 1) == kKernelSize &&
        tflite::SizeOfDimension(filter, 2) == kKernelSize &&
        params.dilation_height_factor == 1 && params.dilation_width_factor == 1 &&
        (in_c == 1 || params.depth_multiplier == 1) &&
        in_c * params.depth_multiplier == out_c;

    if (data->fast) {
        nn_dwconv3x3_params_t &p = data->params;
        p.in_h = tflite::SizeOfDimension(input, 1);
        p.in_w = tflite::SizeOfDimension(input, 2);
        p.in_c = in_c;
        p.out_h = tflite::SizeOfDimension(output, 1);
        p.out_w = tflite::SizeOfDimension(output, 2);
        p.channels = out_c;
        p.stride_h = params.stride_height;
        p.stride_w = params.stride_width;

        /* Per-channel requantization and padding from TFLM's own calculation. */
        tflite::OpDataConv conv = {};
        conv.per_channel_output_multiplier = Persistent<int32_t>(context, out_c * sizeof(int32_t));
        conv.per_channel_output_shift = Persistent<int32_t>(context, out_c * sizeof(int32_t));
        data->fast = conv.per_channel_output_multiplier != nullptr &&
                     conv.per_channel_output_shift != nullptr &&
                     tflite::CalculateOpDataDepthwiseConv(
                         context, node, params, p.in_w, p.in_h, kKernelSize, kKernelSize,
                         p.out_w, p.out_h, kTfLiteInt8, &conv) == kTfLiteOk;
        if (data->fast) {
            p.pad_h = conv.padding.height;
            p.pad_w = conv.padding.width;
            p.input_zero_point = conv.input_zero_point;
            p.output_zero_point = conv.output_zero_point;
            p.act_min = conv.output_activation_min;
            p.act_max = conv.output_activation_max;
            data->fast = nn_dwconv3x3_s8_check(&p) == 0;
        }
        if (data->fast) {
            nn_dwconv3x3_weights_t &w = data->weights;
            const size_t table = nn_dwconv3x3_s8_table_bytes(&p);
            const uint32_t positions = static_cast<uint32_t>(p.out_h) * static_cast<uint32_t>(p.out_w);
            w.filter = Staged<int16_t>(context, nn_dwconv3x3_s8_filter_bytes(&p), positions);
            w.bias = Staged<int32_t>(context, table, positions);
            w.mult = Staged<int32_t>(context, table, positions);
            w.shift = Staged<int32_t>(context, table, positions);
            data->scratch_bytes = nn_dwconv3x3_s8_scratch_bytes(&p);
            data->scratch_index = -1;
            data->check_index = -1;
            data->fast = w.filter != nullptr && w.bias != nullptr && w.mult != nullptr &&
                         w.shift != nullptr &&
                         (data->scratch_bytes <= kTcmScratchBytes ||
                          context->RequestScratchBufferInArena(context, data->scratch_bytes,
                                                               &data->scratch_index) == kTfLiteOk) &&
                         nn_dwconv3x3_s8_prepare(
                             &p, tflite::GetTensorData<int8_t>(filter),
                             tflite::GetTensorData<int32_t>(bias),
                             conv.per_channel_output_multiplier,
                             conv.per_channel_output_shift, &w) == 0;
        }
#if NSX_FB_DW_CHECK
        /* Debug builds only: the buffer counts toward the arena peak. Without it the comparison is skipped. */
        if (data->fast &&
            context->RequestScratchBufferInArena(context, static_cast<size_t>(p.out_h) * p.out_w * p.channels,
                                                 &data->check_index) != kTfLiteOk) {
            data->check_index = -1;
        }
#endif
        if (data->fast) {
            g_fast_dw_layers = g_fast_dw_layers + 1u;
        }
    }

    micro_context->DeallocateTempTfLiteTensor(input);
    micro_context->DeallocateTempTfLiteTensor(filter);
    if (bias != nullptr) {
        micro_context->DeallocateTempTfLiteTensor(bias);
    }
    micro_context->DeallocateTempTfLiteTensor(output);
    return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext *context, TfLiteNode *node) {
    FastDwData *data = static_cast<FastDwData *>(node->user_data);
    if (!data->fast) {
        return RunStock(context, node);
    }
    const TfLiteEvalTensor *input =
        tflite::micro::GetEvalInput(context, node, tflite::kDepthwiseConvInputTensor);
    TfLiteEvalTensor *output =
        tflite::micro::GetEvalOutput(context, node, tflite::kDepthwiseConvOutputTensor);
    auto *scratch = data->scratch_index < 0
                        ? g_tcm_scratch
                        : static_cast<int8_t *>(context->GetScratchBuffer(context, data->scratch_index));
    TF_LITE_ENSURE(context, input != nullptr && output != nullptr && scratch != nullptr);
    int8_t *out = tflite::micro::GetTensorData<int8_t>(output);
    TF_LITE_ENSURE(context, nn_dwconv3x3_s8(&data->params, &data->weights,
                                            tflite::micro::GetTensorData<int8_t>(input),
                                            scratch, out) == 0);

    if (g_fast_dw_check != 0u && data->check_index >= 0) {
        /* Park the fast result and compare it with the stock kernel's. */
        const size_t bytes = static_cast<size_t>(data->params.out_h) * data->params.out_w *
                             data->params.channels;
        auto *saved = static_cast<int8_t *>(context->GetScratchBuffer(context, data->check_index));
        TF_LITE_ENSURE(context, saved != nullptr);
        std::memcpy(saved, out, bytes);
        TF_LITE_ENSURE_STATUS(RunStock(context, node));
        uint32_t mismatches = 0u;
        for (size_t i = 0u; i < bytes; ++i) {
            mismatches += saved[i] != out[i] ? 1u : 0u;
        }
        g_fast_dw_mismatch = g_fast_dw_mismatch + mismatches;
        g_fast_dw_checked = g_fast_dw_checked + 1u;
    }
    return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_FAST_DEPTHWISE_CONV_2D() {
    g_stock = tflite::Register_DEPTHWISE_CONV_2D();
    TFLMRegistration registration = g_stock;
    registration.init = Init;
    registration.prepare = Prepare;
    registration.invoke = Eval;
    return registration;
}
#endif /* __ARM_FEATURE_MVE */
