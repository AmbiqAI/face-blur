#pragma once
/*
 * Face segmentation output -> blur mask and regions, plain C, no allocation.
 * The model sees the whole W x H frame stretched to S x S. Its int8 face
 * logits are thresholded into an S x S mask, dilated by an ellipse that is a
 * disk of `dilate_px` frame pixels, OR-pooled onto cell x cell blocks and
 * split into 8-connected components. Every component's frame rectangle is
 * blurred, written only where the dilated mask is set (face_blur_gate_t), so
 * the blur follows the face outline. tools/face_pipeline_ref.py (seg_*) is
 * the bit-exact reference.
 */
#include <stdint.h>

#include "face_blur.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FACE_SEG_MAX_COMPONENTS 16u
#define FACE_SEG_MAX_SIZE 256u /* mask side S */
#define FACE_SEG_MAX_GRID 64u  /* S / cell must not exceed this */
#define FACE_SEG_MAX_DILATE_PX 128u
#define FACE_SEG_MAX_SPANS (2u * FACE_SEG_MAX_SIZE + 1u)

enum {
    FACE_SEG_EBAD_ARG = -1,
    FACE_SEG_EGRID = -2,    /* grid larger than the caller's buffer or FACE_SEG_MAX_GRID */
    FACE_SEG_ESCRATCH = -3, /* scratch too small */
};

/* q_thr such that logit q is a face pixel iff q > q_thr (q_thr may be -129: every pixel). */
int face_seg_q_threshold(float score_thr, float scale, int32_t zero_point, int32_t *q_thr);

/* mask[i] = q[i] > q_thr for the [size,size] logits; returns the number of set pixels or an error. */
int32_t face_seg_mask(const int8_t *q, uint16_t size, int32_t q_thr, uint8_t *mask);

/* Soft models: lut[256] maps an int8 logit (index q + 128) to a blur weight 0..255,
 * w = clamp((sigmoid((q - zero_point) * scale) - lo) / (hi - lo)) * 255, with 255 at
 * and above hi (the face core is always fully blurred). 0 <= lo < hi <= 1, scale > 0. */
int face_seg_weight_lut(float scale, int32_t zero_point, float lo, float hi, uint8_t *lut);
/* weights[i] = lut[q[i] + 128] for a size x size map; returns the number of nonzero weights. */
int32_t face_seg_weights(const int8_t *q, uint16_t size, const uint8_t *lut, uint8_t *weights);

/*
 * Structuring element for a disk of dilate_px frame pixels in mask pixels of
 * a W x H frame stretched to S x S: half_width[dy + ry] for dy in [-ry, ry] is
 * the largest hx with (hx W)^2 + (dy H)^2 <= (dilate_px S)^2. Writes
 * 2 * ry + 1 entries; returns ry or an error.
 */
int face_seg_spans(uint16_t dilate_px, uint16_t size, uint16_t frame_w, uint16_t frame_h, uint16_t *half_width,
                   uint32_t cap);

/*
 * Dilates the [size,size] mask in place by the spans:
 * out[y][x] = any(mask[y + dy][x - hx .. x + hx]). Scratch holds size * size bytes.
 */
int face_seg_dilate(uint8_t *mask, uint16_t size, const uint16_t *half_width, int ry, uint8_t *scratch,
                    uint32_t scratch_bytes);

/* OR-pool the mask over cell x cell blocks. *grid_w = ceil(size / cell). */
int face_seg_build_grid(const uint8_t *mask, uint16_t size, uint16_t cell, uint8_t *grid, uint32_t grid_cap,
                        uint16_t *grid_w);

/*
 * 8-connected components in raster order of their first cell, as half-open
 * grid boxes (x1, y1, x2, y2) in boxes[4 * k]. More than max_comp
 * components collapse into one box around every set cell. Scratch needs
 * 4 * grid_w * grid_w bytes. Returns the box count or a FACE_SEG_E* code.
 */
int face_seg_components(const uint8_t *grid, uint16_t grid_w, uint16_t max_comp, uint16_t *boxes,
                        void *scratch, uint32_t scratch_bytes);

/* Grid box -> frame rectangle covering every frame pixel whose mask pixel lies in it. */
face_rect_t face_seg_box_to_frame(const uint16_t *box, uint16_t size, uint16_t cell, uint16_t frame_w,
                                  uint16_t frame_h);

#ifdef __cplusplus
}
#endif
