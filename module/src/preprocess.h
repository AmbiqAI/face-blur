#pragma once

#include <cstdint>

#include "model_runner.h"

/* Real-valued input = pixel * scale + offset; quantized with the input tensor's own parameters. */
struct InputNormalization {
    float scale;
    float offset;
};

/*
 * Decodes the JPEG's largest centred region with the frame's aspect ratio at
 * full scale and resamples it to a frame_w x frame_h RGB565 little-endian
 * frame. Returns false on a decode failure or a JPEG larger than the decode
 * buffer; the frame is then unspecified and must not be emitted.
 */
bool preprocess_jpeg_to_frame(const uint8_t *jpeg, uint32_t jpeg_bytes, uint16_t *frame, uint16_t frame_w,
                              uint16_t frame_h);

/* Fills lut[256] with the quantized int8 value of every 8-bit pixel; false unless the input is int8. */
bool preprocess_build_lut_i8(const ModelInput &input, const InputNormalization &normalization,
                             int8_t *lut);

/* Called from the decoder's output callback so long decodes keep other work moving; nullptr = none. */
void preprocess_set_background_hook(void (*hook)(void));
