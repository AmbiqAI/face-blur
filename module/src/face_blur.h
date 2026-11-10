#pragma once
/*
 * Region blur for RGB565 (little-endian) frames, plain C, no allocation.
 *
 * Gaussian blur of sigma (Q4 fixed point) over a rectangle, in place, with
 * replicate padding at the rectangle border so the result depends only on
 * the rectangle's own pixels. Pixels outside the rectangle are never
 * written. Two implementations share one definition:
 *  - FACE_BLUR_GAUSSIAN_REFERENCE: direct separable filter at full
 *    resolution, radius ceil(3 sigma) capped at FACE_BLUR_MAX_RADIUS. Exact
 *    but O(radius) per pixel; it is the golden definition for small sigma.
 *  - FACE_BLUR_GAUSSIAN: for sigma >= 4 the rectangle is box-downsampled by
 *    D = floor(sigma / 2), Gaussian-filtered at low resolution with the
 *    residual sigma and bilinearly upsampled (integer arithmetic throughout;
 *    tools/face_pipeline_ref.py is the bit-exact reference). Below sigma 4 it
 *    is the direct filter.
 *  - FACE_BLUR_PIXELATE: block mosaic, documented fallback when a Gaussian
 *    would be too weak or too slow.
 * Channels are filtered in their native 5/6/5-bit units, weights are Q15.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FACE_BLUR_MAX_RADIUS 12
#define FACE_BLUR_MAX_DOWNSAMPLE 64u
#define FACE_BLUR_MAX_RECTS 16u

typedef struct {
    uint16_t x1, y1, x2, y2; /* half-open pixel rectangle, clipped to the frame */
} face_rect_t;

typedef enum {
    FACE_BLUR_GAUSSIAN = 0,
    FACE_BLUR_GAUSSIAN_REFERENCE = 1,
    FACE_BLUR_PIXELATE = 2,
} face_blur_mode_t;

typedef struct {
    uint8_t mode;         /* face_blur_mode_t */
    uint8_t strength;     /* sigma = longer side * strength / 256 (32 -> side / 8) */
    uint8_t sigma_min_q4; /* lower bound for sigma, Q4 (32 -> 2.0 px) */
    uint8_t sigma_max;    /* upper bound for sigma, pixels */
} face_blur_config_t;

typedef struct {
    uint8_t *data;
    uint32_t bytes;
} face_blur_scratch_t;

enum {
    FACE_BLUR_EBAD_ARG = -1,
    FACE_BLUR_EBAD_RECT = -2,  /* empty or outside the frame */
    FACE_BLUR_ESCRATCH = -3,   /* scratch too small even at the coarsest pyramid */
    FACE_BLUR_EBAD_MODE = -4,
};

/* Scratch bytes that make every rectangle of a w x h frame blurrable. */
uint32_t face_blur_scratch_bytes(uint16_t width, uint16_t height);

/* sigma_q4 for a rectangle under the config's strength and bounds. */
uint16_t face_blur_sigma_q4(const face_blur_config_t *cfg, const face_rect_t *rect);

/* Blurs one rectangle in place. Returns 0 or a FACE_BLUR_E* code; on error
 * the rectangle is left unchanged (the caller must treat it as not sanitized). */
int face_blur_rect(uint16_t *frame, uint16_t width, uint16_t height, const face_rect_t *rect,
                   uint16_t sigma_q4, face_blur_mode_t mode, const face_blur_scratch_t *scratch);

#define FACE_BLUR_GATE_MAX_SIDE 512u

/*
 * Optional write mask for a blur over a size x size grid (size <= 256) laid over
 * the frame_w x frame_h frame.
 * soft == 0: frame pixel (fx, fy) is written only when mask[my * size + mx] is
 *   set, with mx = fx * size / frame_w and my = fy * size / frame_h (floor).
 * soft != 0: mask holds blur weights 0..255, sampled bilinearly at pixel centres
 *   (edge clamped); the pixel becomes blur * w + original * (1 - w), and 255 writes
 *   the blurred value exactly.
 */
typedef struct {
    const uint8_t *mask;
    uint16_t size;
    uint16_t frame_w;
    uint16_t frame_h;
    uint8_t soft;
} face_blur_gate_t;

/* The write weight (0 keep .. 256 blurred value) the gate gives frame pixel (fx, fy); -1 on a bad
 * argument. Same sampling as face_blur_rect_gated(); for tests and diagnostics. */
int face_blur_gate_sample(const face_blur_gate_t *gate, uint16_t fx, uint16_t fy);

/* face_blur_rect() writing only the pixels the gate selects (gate NULL = all). */
int face_blur_rect_gated(uint16_t *frame, uint16_t width, uint16_t height, const face_rect_t *rect,
                         uint16_t sigma_q4, face_blur_mode_t mode, const face_blur_scratch_t *scratch,
                         const face_blur_gate_t *gate);

/* Privacy fallback: the whole frame with sigma = longer side * strength / 256. */
int face_blur_full_frame(uint16_t *frame, uint16_t width, uint16_t height,
                         const face_blur_config_t *cfg, const face_blur_scratch_t *scratch);

/* Builds the Q15 Gaussian taps for sigma_q4 (sum exactly 32768); returns the radius. */
int face_blur_kernel(uint16_t sigma_q4, int max_radius, int32_t *taps);

#ifdef __cplusplus
}
#endif
