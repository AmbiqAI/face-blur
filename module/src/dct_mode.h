#pragma once
/*
 * JPEG-domain face blur: camera JPEG -> entropy decode to DCT coefficients
 * (jpeg_dct.c) -> INT8 model on the 40x32 block grid -> per-block blur
 * weights -> coefficient blur -> re-encoded JPEG. No IDCT, colour
 * conversion or pixel blur. Owns two output buffers so one JPEG can be on
 * its way to the host while the next frame is processed; only blurred (or,
 * after a failure, wholly smeared) JPEGs can be claimed.
 */
#include <cstddef>
#include <cstdint>

#include "model_runner.h"

struct DctModeTimings {
    uint32_t decode_us;      /* entropy decode to coefficients */
    uint32_t preprocess_us;  /* coefficients -> model input */
    uint32_t inference_us;
    uint32_t postprocess_us; /* weights, regions, radii */
    uint32_t blur_us;        /* coefficient blur */
    uint32_t encode_us;      /* entropy re-encode */
};

struct DctModeResult {
    uint8_t flags;   /* NSXV_FACE_FLAG_* */
    uint8_t regions; /* 8-connected groups of blurred blocks (saturates at 255) */
    DctModeTimings timings;
};

typedef bool (*DctInvokeFn)(uint32_t *inference_us);
typedef void (*DctStageFn)(uint8_t stage);

void dct_mode_set_stage_hook(DctStageFn hook);

#define DCT_MODE_GRID_W 40u
#define DCT_MODE_GRID_H 30u
#define DCT_MODE_GRID_H_PAD 32u
#define DCT_MODE_OUT_BYTES (64u * 1024u)
/* Whole-frame smear after a failure: every block DC-only, averaged over (2r+1)^2 blocks. */
#define DCT_MODE_FALLBACK_RADIUS 6u

/* Default score_threshold. WIDER val, INT8, face-parsing masks: whole face 0.723, at least half 0.931, 9.1 % of the
 * frame blurred (matching the pixel model at 0.35). */
constexpr float kDctDefaultThreshold = 0.20f;

/* score_threshold in (0, 1): probability at which a block's weight reaches 1 (the face core). */
bool dct_mode_configure(float score_threshold, uint8_t strength, bool drop_on_failure, char *why, size_t why_len);
/* The model takes int8 [1,32,40,66] coefficients and returns one int8 [1,32,40,1] logit map. */
bool dct_mode_model_ok(const ModelRunner &runner, char *why, size_t why_len);
/* Blurs one camera JPEG into a free output buffer. False: nothing may be sent (flags say why). */
bool dct_mode_process(const uint8_t *jpeg, uint32_t jpeg_bytes, ModelRunner &runner, DctInvokeFn invoke,
                      DctModeResult *result);
/* The newest blurred JPEG, untouched until dct_mode_release(slot); nullptr when none is waiting. */
const uint8_t *dct_mode_claim_send(int *slot, uint32_t *bytes);
void dct_mode_release(int slot);
void dct_mode_invalidate();
uint32_t dct_mode_dropped();
uint32_t dct_mode_fallbacks();
uint32_t dct_mode_inference_errors();
