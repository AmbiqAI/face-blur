#if defined(__ARM_FEATURE_MVE)
/*
 * CONV_2D registration that routes non-overlapping int8 patch convolutions (kernel == stride,
 * VALID padding, the model's 8x8 stem) to nn_patchconv_s8 and everything else to the stock
 * kernel. Bias, multipliers and shifts are prepared once at Prepare; the filter is read through
 * the eval tensor, so weight staging still applies.
 */
#include "fast_conv.h"

#include <cstring>

#include "nn_kernels.h"
#include "tensorflow/lite/micro/c/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

extern "C" {
/* Debug over SWD: 1 = also run the stock kernel and count differing bytes. */
volatile uint32_t g_fast_conv_check = 0u;
volatile uint32_t g_fast_conv_mismatch = 0u;
volatile uint32_t g_fast_conv_layers = 0u;
volatile uint32_t g_fast_conv_checked = 0u;
}

namespace {

struct FastConvData {
    void *stock;
    bool fast;
    nn_patchconv_params_t params;
    int32_t *bias;
    int32_t *mult;
    int32_t *shift;
};

TFLMRegistration g_stock;
const void *g_bound_input = nullptr;
FastConvGather g_bound_gather = nullptr;
void *g_bound_ctx = nullptr;
bool g_bound_used = false;
/* Two gathered patches, in DTCM (default .bss). */
int8_t g_patch_buf[2 * NN_PATCHCONV_MAX_K] __attribute__((aligned(16)));

TfLiteStatus RunStock(TfLiteContext *context, TfLiteNode *node) {
    FastConvData *data = static_cast<FastConvData *>(node->user_data);
    node->user_data = data->stock;
    const TfLiteStatus status = g_stock.invoke(context, node);
    node->user_data = data;
    return status;
}

void *Init(TfLiteContext *context, const char *buffer, size_t length) {
    auto *data = static_cast<FastConvData *>(context->AllocatePersistentBuffer(context, sizeof(FastConvData)));
    if (data == nullptr) {
        return nullptr;
    }
    std::memset(data, 0, sizeof(*data));
    data->stock = g_stock.init != nullptr ? g_stock.init(context, buffer, length) : nullptr;
    return data;
}

template <typename T>
T *Persistent(TfLiteContext *context, size_t count) {
    return static_cast<T *>(context->AllocatePersistentBuffer(context, count * sizeof(T)));
}

TfLiteStatus Prepare(TfLiteContext *context, TfLiteNode *node) {
    TF_LITE_ENSURE(context, node->user_data != nullptr);
    TF_LITE_ENSURE(context, node->builtin_data != nullptr);
    FastConvData *data = static_cast<FastConvData *>(node->user_data);
    node->user_data = data->stock;
    const TfLiteStatus stock_status = g_stock.prepare(context, node);
    node->user_data = data;
    TF_LITE_ENSURE_STATUS(stock_status);

    const auto &params = *static_cast<const TfLiteConvParams *>(node->builtin_data);
    tflite::MicroContext *mc = tflite::GetMicroContext(context);
    TfLiteTensor *input = mc->AllocateTempInputTensor(node, tflite::kConvInputTensor);
    TfLiteTensor *filter = mc->AllocateTempInputTensor(node, tflite::kConvWeightsTensor);
    TfLiteTensor *bias = mc->AllocateTempInputTensor(node, tflite::kConvBiasTensor);
    TfLiteTensor *output = mc->AllocateTempOutputTensor(node, tflite::kConvOutputTensor);
    TF_LITE_ENSURE(context, input != nullptr && filter != nullptr && output != nullptr);

    nn_patchconv_params_t &p = data->params;
    p.in_h = tflite::SizeOfDimension(input, 1);
    p.in_w = tflite::SizeOfDimension(input, 2);
    p.in_c = tflite::SizeOfDimension(input, 3);
    p.kh = tflite::SizeOfDimension(filter, 1);
    p.kw = tflite::SizeOfDimension(filter, 2);
    p.out_h = tflite::SizeOfDimension(output, 1);
    p.out_w = tflite::SizeOfDimension(output, 2);
    p.out_c = tflite::SizeOfDimension(output, 3);
    const auto *quant = static_cast<const TfLiteAffineQuantization *>(filter->quantization.params);
    data->fast = input->type == kTfLiteInt8 && filter->type == kTfLiteInt8 && output->type == kTfLiteInt8 &&
                 bias != nullptr && bias->type == kTfLiteInt32 && filter->quantization.type == kTfLiteAffineQuantization &&
                 quant != nullptr && quant->scale != nullptr && quant->scale->size == p.out_c &&
                 tflite::SizeOfDimension(filter, 3) == p.in_c && tflite::SizeOfDimension(filter, 0) == p.out_c &&
                 params.stride_height == p.kh && params.stride_width == p.kw && p.kh > 1 &&
                 params.dilation_height_factor == 1 && params.dilation_width_factor == 1 &&
                 params.padding == kTfLitePaddingValid;
    if (data->fast) {
        tflite::OpDataConv conv = {};
        conv.per_channel_output_multiplier = Persistent<int32_t>(context, p.out_c);
        conv.per_channel_output_shift = Persistent<int32_t>(context, p.out_c);
        data->fast = conv.per_channel_output_multiplier != nullptr && conv.per_channel_output_shift != nullptr &&
                     tflite::CalculateOpDataConv(context, node, params, p.in_w, p.in_h, p.kw, p.kh, p.out_w,
                                                 p.out_h, kTfLiteInt8, &conv) == kTfLiteOk &&
                     conv.padding.width == 0 && conv.padding.height == 0 && conv.filter_zero_point == 0;
        if (data->fast) {
            p.output_zero_point = conv.output_zero_point;
            p.act_min = conv.output_activation_min;
            p.act_max = conv.output_activation_max;
            data->mult = conv.per_channel_output_multiplier;
            data->shift = conv.per_channel_output_shift;
            data->bias = Persistent<int32_t>(context, p.out_c);
            data->fast = data->bias != nullptr && nn_patchconv_s8_check(&p) == 0;
        }
        if (data->fast) {
            const int32_t k = p.kh * p.kw * p.in_c;
            const int8_t *w = tflite::GetTensorData<int8_t>(filter);
            const int32_t *b = tflite::GetTensorData<int32_t>(bias);
            for (int32_t c = 0; c < p.out_c; ++c) {
                int32_t sum = 0;
                for (int32_t i = 0; i < k; ++i) {
                    sum += w[(size_t)c * k + i];
                }
                data->bias[c] = b[c] - conv.input_zero_point * sum;
            }
            g_fast_conv_layers = g_fast_conv_layers + 1u;
        }
    }
    mc->DeallocateTempTfLiteTensor(input);
    mc->DeallocateTempTfLiteTensor(filter);
    if (bias != nullptr) {
        mc->DeallocateTempTfLiteTensor(bias);
    }
    mc->DeallocateTempTfLiteTensor(output);
    return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext *context, TfLiteNode *node) {
    FastConvData *data = static_cast<FastConvData *>(node->user_data);
    if (!data->fast) {
        return RunStock(context, node);
    }
    const TfLiteEvalTensor *input = tflite::micro::GetEvalInput(context, node, tflite::kConvInputTensor);
    const TfLiteEvalTensor *filter = tflite::micro::GetEvalInput(context, node, tflite::kConvWeightsTensor);
    TfLiteEvalTensor *output = tflite::micro::GetEvalOutput(context, node, tflite::kConvOutputTensor);
    TF_LITE_ENSURE(context, input != nullptr && filter != nullptr && output != nullptr);
    int8_t *out = tflite::micro::GetTensorData<int8_t>(output);
    const int8_t *in = tflite::micro::GetTensorData<int8_t>(input);
    const bool fused = g_bound_gather != nullptr && in == g_bound_input;
    TF_LITE_ENSURE(context, nn_patchconv_s8(&data->params, fused ? nullptr : in,
                                            tflite::micro::GetTensorData<int8_t>(filter), data->bias, data->mult,
                                            data->shift, g_patch_buf, out, fused ? g_bound_gather : nullptr,
                                            g_bound_ctx) == 0);
    if (fused) {
        g_bound_used = true;
    }
    /* The stock comparison needs the real input tensor, which a fused layer never wrote. */
    if (g_fast_conv_check != 0u && !fused) {
        /* Rerun the stock kernel into the same output and compare checksums of the two results
         * (no spare buffer the size of the output is available here). */
        const size_t bytes = static_cast<size_t>(data->params.out_h) * data->params.out_w * data->params.out_c;
        uint32_t sum_fast = 0u;
        for (size_t i = 0u; i < bytes; ++i) {
            sum_fast = sum_fast * 31u + static_cast<uint8_t>(out[i]);
        }
        TF_LITE_ENSURE_STATUS(RunStock(context, node));
        uint32_t sum_stock = 0u;
        for (size_t i = 0u; i < bytes; ++i) {
            sum_stock = sum_stock * 31u + static_cast<uint8_t>(out[i]);
        }
        g_fast_conv_mismatch = g_fast_conv_mismatch + (sum_fast != sum_stock ? 1u : 0u);
        g_fast_conv_checked = g_fast_conv_checked + 1u;
    }
    return kTfLiteOk;
}

}  // namespace

bool fast_conv_bind_input(const void *input, FastConvGather gather, void *ctx) {
    if (input == nullptr || gather == nullptr || g_fast_conv_layers == 0u) {
        return false;
    }
    g_bound_input = input;
    g_bound_gather = gather;
    g_bound_ctx = ctx;
    g_bound_used = false;
    return true;
}

bool fast_conv_unbind_input() {
    const bool used = g_bound_used;
    g_bound_input = nullptr;
    g_bound_gather = nullptr;
    g_bound_ctx = nullptr;
    g_bound_used = false;
    return used;
}

TFLMRegistration Register_FAST_CONV_2D(TFLMRegistration stock) {
    g_stock = stock;
    TFLMRegistration registration = stock;
    registration.init = Init;
    registration.prepare = Prepare;
    registration.invoke = Eval;
    return registration;
}
#else
#include "fast_conv.h"

bool fast_conv_bind_input(const void *, FastConvGather, void *) { return false; }
bool fast_conv_unbind_input() { return false; }
#endif /* __ARM_FEATURE_MVE */
