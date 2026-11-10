#pragma once
/*
 * Face-blur mode: camera JPEG -> 320x240 RGB565 frame -> the whole frame
 * stretched to the S x S input of an INT8 face segmenter -> face mask ->
 * Gaussian blur written only inside the (dilated) mask -> sanitized frame.
 * Owns two frame buffers and their states so no caller can send a frame that
 * has not been sanitized: one buffer can be on its way to the host while the
 * next frame is processed in the other.
 */
#include <cstddef>
#include <cstdint>

#include "face_blur.h"
#include "model_runner.h"
#include "preprocess.h"
#include "face_blur_types.h"

struct FaceModeTimings {
    uint32_t decode_us;
    uint32_t preprocess_us;
    uint32_t inference_us;
    uint32_t postprocess_us;
    uint32_t blur_us;
};

#define FACE_MODE_MAX_REGIONS 16u

struct FaceModeResult {
    uint8_t flags; /* NSXV_FACE_FLAG_* */
    uint8_t face_count; /* blurred mask regions (8-connected components) */
    face_rect_t rects[FACE_MODE_MAX_REGIONS];
    uint8_t scores[FACE_MODE_MAX_REGIONS];
    FaceModeTimings timings;
};

/* Runs the loaded model on its (already filled) input; reports compute time. */
typedef bool (*FaceInvokeFn)(uint32_t *inference_us);

bool face_mode_enabled();
const nsxv_face_blur_config_t &face_mode_config();
nsxv_face_blur_config_t face_mode_default_config();
/* Validates and applies a host configuration; false (with `why`) leaves the current one. */
bool face_mode_configure(const nsxv_face_blur_config_t &config, char *why, size_t why_len);
/* The loaded model is a face segmenter: int8 [1,S,S,1|3] input, one int8 [1,S,S,1] logit output,
 * S <= FACE_SEG_MAX_SIZE. Box detectors are refused. */
bool face_mode_model_ok(const ModelRunner &runner, char *why, size_t why_len);

/*
 * Decode, segment and blur one captured JPEG into a buffer that is not being
 * sent. Returns true when that frame is sanitized (claim it with
 * face_mode_claim_send()); false means nothing may be sent (the result's
 * flags say why). Never returns true with an unblurred face region: model or
 * blur failures end in the configured fallback. Both buffers busy (one
 * sanitized and unclaimed, one sending) drops the older unclaimed frame.
 */
bool face_mode_process(const uint8_t *jpeg, uint32_t jpeg_bytes, ModelRunner &runner,
                       const InputNormalization &normalization, FaceInvokeFn invoke,
                       FaceModeResult *result);
/*
 * Hands the newest sanitized frame to the sender: the buffer stays untouched
 * until face_mode_release(slot). nullptr when no sanitized frame is waiting.
 */
const uint16_t *face_mode_claim_send(int *slot);
void face_mode_release(int slot);
/* Marks every unclaimed buffer as not sendable (stream stop, model change,
 * mode change). Buffers already claimed are sanitized and stay with the sender. */
void face_mode_invalidate();
/* Counters for the stats packet. */
uint32_t face_mode_dropped();
uint32_t face_mode_fallbacks();
uint32_t face_mode_inference_errors();
